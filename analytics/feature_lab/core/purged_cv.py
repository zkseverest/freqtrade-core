"""
Purged K-fold с embargo, MDA и кластерный MDA (López de Prado, AFML гл. 7–8; MLAM гл. 4, 6).

Зачем (MACross-2H §27.19, 14.09.2026): метки состояния окна перекрываются (горизонт H баров), обычный
K-fold и TimeSeriesSplit дают утечку через соседние бары; permutation importance по одному признаку
занижает важность коллинеарных групп (эффект замещения). Здесь:
  • PurgedKFold — тестовые блоки непрерывны; из обучения убираются бары, чьё окно метки заходит в тест
    (purge = horizon баров перед тестом) и embargo баров после теста;
  • mda — Mean Decrease Accuracy: падение метрики на тесте при перестановке признака, среднее по фолдам;
  • feature_clusters — кластеризация признаков по расстоянию корреляций sqrt(0.5·(1−ρ)) (MLAM §4.4),
    k выбирается по силуэту (ONC-lite: K-means, k = 2..max_k);
  • clustered_mda — перестановка всех признаков кластера вместе (MLAM §6.5) — важность без замещения.
Метрика: Спирмен предсказания с целью (регрессия) или ROC AUC (класс). Модель — XGBoost с параметрами
детектора EmV (`_xvg_l2_detector.PARAMS`), чтобы отбор и прод были одной моделью.
"""
from __future__ import annotations

import os
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, silhouette_samples
import xgboost as xgb

_N_JOBS = int(os.environ.get("FL_N_JOBS", "4"))
XGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=20, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist", verbosity=0)


class PurgedKFold:
    """K непрерывных тестовых блоков; обучение — всё вне блока минус purge (horizon баров до теста)
    и embargo (баров после теста)."""

    def __init__(self, n_splits: int = 5, horizon: int = 36, embargo: int = 36) -> None:
        self.n_splits, self.horizon, self.embargo = n_splits, horizon, embargo

    def split(self, n: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        edges = np.linspace(0, n, self.n_splits + 1, dtype=int)
        idx = np.arange(n)
        for i in range(self.n_splits):
            a, b = edges[i], edges[i + 1]
            te = idx[a:b]
            tr = idx[(idx < a - self.horizon) | (idx >= b + self.embargo)]
            yield tr, te


def make_model(task: str, seed: int = 42):
    """XGBoost под задачу: 'reg' — регрессор, 'clf' — классификатор."""
    if task == "clf":
        return xgb.XGBClassifier(**XGB_PARAMS, n_jobs=_N_JOBS, random_state=seed)
    return xgb.XGBRegressor(**XGB_PARAMS, n_jobs=_N_JOBS, random_state=seed)


def score(task: str, y: np.ndarray, p: np.ndarray) -> float:
    """Спирмен (регрессия) или AUC (класс); NaN при вырождении."""
    if task == "clf":
        return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    r = spearmanr(y, p).correlation
    return float(r) if np.isfinite(r) else np.nan


def _predict(model, X: np.ndarray, task: str) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if task == "clf" else model.predict(X)


def mda(X: pd.DataFrame, y: pd.Series, task: str, cv: PurgedKFold, n_repeats: int = 3,
        seed: int = 42, groups: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """
    MDA по фолдам: importance = score(база) − score(с переставленным признаком / кластером).
    groups — {имя: [признаки]} для кластерного MDA; без groups — по одному признаку.
    Возвращает (таблица фолд × признак, Series средних по фолдам) и базовые скоры фолдов в атрибуте `base_scores`.
    """
    cols = list(X.columns)
    Xv, yv = X.to_numpy(float), y.to_numpy(float)
    units = groups if groups else {c: [c] for c in cols}
    rng = np.random.default_rng(seed)
    rows, base_scores = [], []
    for k, (tr, te) in enumerate(cv.split(len(Xv))):
        if len(tr) < 500 or len(te) < 200:
            continue
        m = make_model(task, seed).fit(Xv[tr], yv[tr])
        base = score(task, yv[te], _predict(m, Xv[te], task))
        base_scores.append(base)
        row = {}
        for name, feats in units.items():
            ci = [cols.index(f) for f in feats]
            drops = []
            for _ in range(n_repeats):
                Xp = Xv[te].copy()
                perm = rng.permutation(len(te))
                Xp[:, ci] = Xp[perm][:, ci]
                drops.append(base - score(task, yv[te], _predict(m, Xp, task)))
            row[name] = float(np.mean(drops))
        rows.append(pd.Series(row, name=f"fold{k}"))
    tab = pd.DataFrame(rows)
    mean = tab.mean(axis=0).sort_values(ascending=False) if not tab.empty else pd.Series(dtype=float)
    mean.attrs["base_scores"] = base_scores
    return tab, mean


def feature_clusters(X: pd.DataFrame, max_k: int = 20, seed: int = 42) -> dict[str, list[str]]:
    """Кластеры признаков по корреляционному расстоянию, k по среднему силуэту (ONC-lite, MLAM §4.4)."""
    corr = X.corr().fillna(0.0).to_numpy()
    dist = np.sqrt(0.5 * (1.0 - corr))
    np.fill_diagonal(dist, 0.0)
    n = dist.shape[0]
    best_k, best_q, best_lab = None, -np.inf, None
    for k in range(2, min(max_k, n - 1) + 1):
        lab = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(dist)
        if len(np.unique(lab)) < 2:
            continue
        sil = silhouette_samples(dist, lab, metric="precomputed")
        q = sil.mean() / (sil.std() + 1e-9)          # критерий ONC: t-статистика силуэта
        if q > best_q:
            best_k, best_q, best_lab = k, q, lab
    if best_lab is None:
        return {"c0": list(X.columns)}
    out: dict[str, list[str]] = {}
    for c, lab in zip(X.columns, best_lab):
        out.setdefault(f"c{lab}", []).append(c)
    return out


def yearly_walkforward(X: pd.DataFrame, y: pd.Series, years: pd.Series, task: str, horizon: int,
                       seed: int = 42, min_train: int = 3000) -> pd.DataFrame:
    """Обучение на всех барах ДО года Y (минус purge horizon), тест на году Y — скор по годам."""
    rows = []
    Xv, yv, yr = X.to_numpy(float), y.to_numpy(float), years.to_numpy()
    for Y in sorted(np.unique(yr)):
        te = np.flatnonzero(yr == Y)
        if len(te) == 0:
            continue
        tr = np.flatnonzero(np.arange(len(yr)) < te[0] - horizon)
        if len(tr) < min_train:
            continue
        m = make_model(task, seed).fit(Xv[tr], yv[tr])
        p = _predict(m, Xv[te], task)
        rows.append({"year": int(Y), "n_train": int(len(tr)), "n_test": int(len(te)), "score": score(task, yv[te], p),
                     "share_flag_p50": float(np.mean(p > np.median(p)))})
    return pd.DataFrame(rows)
