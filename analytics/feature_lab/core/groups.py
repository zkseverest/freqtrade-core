"""
Редукция внутри группы: PCA + aggregations (+ rolling rank опционально).
Цель — ужать 10–20 коррелированных индикаторов одной семьи в 3–5 ортогональных.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_group(features: pd.DataFrame, n_components: int = 2, prefix: str = "pca") -> pd.DataFrame:
    """PCA внутри группы. Возвращает n компонент."""
    X = features.dropna()
    if len(X) < 100 or X.shape[1] < 2:
        return pd.DataFrame(index=features.index)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    n = min(n_components, X.shape[1])
    pca = PCA(n_components=n)
    comps = pca.fit_transform(Xs)
    cols = [f"{prefix}_pc{i+1}" for i in range(n)]
    out = pd.DataFrame(comps, index=X.index, columns=cols)
    return out.reindex(features.index)


def rank_transform_group(features: pd.DataFrame, window: int = 200, prefix: str = "rank") -> pd.DataFrame:
    """Rolling rank каждой фичи (нормализация без хвостов)."""
    out = pd.DataFrame(index=features.index)
    for col in features.columns:
        out[f"{prefix}_{col}"] = features[col].rolling(window).rank(pct=True)
    return out


def aggregate_group(features: pd.DataFrame, prefix: str = "agg") -> pd.DataFrame:
    """Cross-sectional агрегации в группе (mean/std/min/max/range по строке)."""
    out = pd.DataFrame(index=features.index)
    out[f"{prefix}_mean"] = features.mean(axis=1)
    out[f"{prefix}_std"] = features.std(axis=1)
    out[f"{prefix}_min"] = features.min(axis=1)
    out[f"{prefix}_max"] = features.max(axis=1)
    out[f"{prefix}_range"] = out[f"{prefix}_max"] - out[f"{prefix}_min"]
    return out


def reduce_group(
    features: pd.DataFrame,
    group_name: str,
    use_pca: bool = True,
    use_rank: bool = False,
    use_agg: bool = True,
    pca_components: int = 2,
) -> pd.DataFrame:
    """Полная редукция группы: PCA + aggregations (+ rank опционально)."""
    parts = []
    if use_pca:
        parts.append(pca_group(features, n_components=pca_components, prefix=f"{group_name}_pca"))
    if use_agg:
        parts.append(aggregate_group(features, prefix=f"{group_name}_agg"))
    if use_rank:
        parts.append(rank_transform_group(features, prefix=f"{group_name}_rank"))
    if not parts:
        return features
    return pd.concat(parts, axis=1)
