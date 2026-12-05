"""
Кластеризация пар по профилю feature importance (адаптация cluster_pairs.py под
новый index.json формат от batch_run_fl_multipair_ppr.py).

Что делает:
  1. Для каждого direction (stage1, ppr_long, ppr_short) собирает матрицу pair × feature.
  2. Нормализует каждую пару L2 (убирает абсолютный масштаб perm).
  3. K-means с выбором k через silhouette.
  4. Для каждого кластера: топ-фичи, входящие пары, доминирующая группа.
  5. Главный анализ — overlap внутри vs между кластерами:
     если внутри пары делят >30% топ-фич, а между кластерами <15% — есть смысл
     делать отдельные модели на кластер.

Запуск:
    cd /home/dev/trade/analytics
    python3 cluster_features_multipair.py \
        --index runs/feature_lab/multipair_20260523_115604/index.json \
        --out runs/feature_lab/multipair_20260523_115604/clusters/ \
        --analytics-root /home/dev/trade/analytics
"""
from __future__ import annotations
import argparse
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")


def load_pair_matrix(index: dict, direction: str, analytics_root: Path,
                     top_n: int = 50) -> pd.DataFrame:
    """Возвращает DataFrame: rows=pairs, columns=features, values=perm score."""
    rows = {}
    for pair, runs in index["pairs"].items():
        if direction not in runs:
            continue
        sj = analytics_root / runs[direction] / "stages.json"
        if not sj.exists():
            continue
        stages = json.loads(sj.read_text())
        perm = pd.Series(stages.get("perm_scores", {})).sort_values(ascending=False).head(top_n)
        # Только положительные (отрицательные → шум)
        perm = perm[perm > 0]
        rows[pair] = perm.to_dict()
    df = pd.DataFrame(rows).T.fillna(0.0)
    return df


def cluster_pairs(mat: pd.DataFrame, direction: str, out_dir: Path,
                  fixed_k: int | None = None) -> dict:
    """K-means + silhouette + визуализация."""
    pairs = list(mat.index)
    if len(pairs) < 4:
        return {}

    X = normalize(mat.values, norm="l2")
    max_k = min(7, len(pairs) - 1)
    silhouettes = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X)
        silhouettes.append((k, silhouette_score(X, labels)))
    best_k = max(silhouettes, key=lambda x: x[1])[0]
    k_use = fixed_k or best_k

    km = KMeans(n_clusters=k_use, random_state=42, n_init=20)
    labels = km.fit_predict(X)
    sil_final = silhouette_score(X, labels)

    # PCA 2D для визуализации
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(11, 7))
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800", "#795548", "#607D8B"]
    for cl in range(k_use):
        idx = np.where(labels == cl)[0]
        ax.scatter(coords[idx, 0], coords[idx, 1], color=colors[cl % len(colors)],
                   s=140, zorder=3, label=f"Cluster {cl+1} ({len(idx)} пар)")
        for i in idx:
            ax.annotate(pairs[i], (coords[i, 0], coords[i, 1]),
                        fontsize=8, ha="center", va="bottom",
                        xytext=(0, 7), textcoords="offset points")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)")
    ax.set_title(f"Clusters by feature importance — {direction}\n"
                 f"k={k_use}, silhouette={sil_final:.3f}, n_pairs={len(pairs)}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f"{direction}_clusters_pca.png", dpi=120)
    plt.close()

    # Топ фичи кластера
    clusters_data: dict = {}
    for cl in range(k_use):
        cl_pairs = [pairs[i] for i in range(len(pairs)) if labels[i] == cl]
        cl_top = mat.loc[cl_pairs].mean().sort_values(ascending=False).head(15)
        clusters_data[cl] = {
            "pairs": cl_pairs,
            "top_features": cl_top.index.tolist(),
            "top_features_scores": cl_top.to_dict(),
        }
    return {
        "k": k_use,
        "silhouette": sil_final,
        "silhouette_curve": silhouettes,
        "clusters": clusters_data,
    }


def overlap_analysis(mat: pd.DataFrame, cluster_info: dict, top_n: int = 20) -> dict:
    """
    Считает: средний Jaccard top-N фич ВНУТРИ кластера и МЕЖДУ кластерами.
    Если внутри >> между — кластеризация осмысленна.
    """
    pairs = list(mat.index)
    # top-N фич каждой пары
    pair_top = {p: set(mat.loc[p].sort_values(ascending=False).head(top_n).index)
                for p in pairs if mat.loc[p].sum() > 0}

    def jaccard(a: set, b: set) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    cluster_assign = {}
    for cl_id, info in cluster_info["clusters"].items():
        for p in info["pairs"]:
            cluster_assign[p] = cl_id

    within_pairs, between_pairs = [], []
    for p1, p2 in combinations(pair_top.keys(), 2):
        j = jaccard(pair_top[p1], pair_top[p2])
        if cluster_assign.get(p1) == cluster_assign.get(p2):
            within_pairs.append(j)
        else:
            between_pairs.append(j)

    within_mean = np.mean(within_pairs) if within_pairs else 0.0
    between_mean = np.mean(between_pairs) if between_pairs else 0.0

    # Stable features per cluster: топ-фичи которые делят >=50% пар кластера
    cluster_stable = {}
    for cl_id, info in cluster_info["clusters"].items():
        cl_pairs = info["pairs"]
        feat_counts = {}
        for p in cl_pairs:
            if p in pair_top:
                for f in pair_top[p]:
                    feat_counts[f] = feat_counts.get(f, 0) + 1
        threshold = len(cl_pairs) * 0.5
        stable = [f for f, c in feat_counts.items() if c >= threshold]
        # Sort by frequency desc
        stable.sort(key=lambda f: -feat_counts[f])
        cluster_stable[cl_id] = {
            "stable_features": stable,
            "counts": {f: feat_counts[f] for f in stable},
        }

    return {
        "within_cluster_jaccard": within_mean,
        "between_cluster_jaccard": between_mean,
        "improvement_factor": within_mean / max(between_mean, 0.001),
        "cluster_stable_features": cluster_stable,
    }


def write_report(direction: str, cluster_info: dict, overlap: dict, out_dir: Path) -> None:
    lines = [
        f"# Cluster analysis — {direction}",
        "",
        f"- k={cluster_info['k']}, silhouette={cluster_info['silhouette']:.3f}",
        f"- Silhouette curve: " + ", ".join(f"k={k}:{s:.2f}" for k, s in cluster_info["silhouette_curve"]),
        "",
        "## Overlap анализ",
        "",
        f"- Средний Jaccard top-20 **внутри кластера**: **{overlap['within_cluster_jaccard']:.3f}**",
        f"- Средний Jaccard top-20 **между кластерами**: **{overlap['between_cluster_jaccard']:.3f}**",
        f"- Улучшение (within/between): **{overlap['improvement_factor']:.2f}×**",
        "",
        "**Интерпретация:**",
        f"- < 1.3× → кластеризация бессмысленна, пары однородны",
        f"- 1.3-2.0× → слабая структура, можно но не нужно делать разные модели",
        f"- > 2.0× → ОСМЫСЛЕННО делать отдельную модель на кластер",
        "",
        "## Состав кластеров",
        "",
    ]
    for cl_id, info in cluster_info["clusters"].items():
        stable = overlap["cluster_stable_features"][cl_id]
        lines.append(f"### Cluster {cl_id+1} ({len(info['pairs'])} пар)")
        lines.append("")
        lines.append(f"**Пары:** {', '.join(info['pairs'])}")
        lines.append("")
        lines.append(f"**Стабильные фичи кластера** (в топ-20 у ≥50% пар кластера, {len(stable['stable_features'])} шт):")
        for f in stable["stable_features"][:15]:
            cnt = stable["counts"][f]
            lines.append(f"- `{f}` ({cnt}/{len(info['pairs'])} пар)")
        lines.append("")

    out_path = out_dir / f"{direction}_cluster_report.md"
    out_path.write_text("\n".join(lines))
    print(f"✅ {out_path}")
    print(f"   k={cluster_info['k']} sil={cluster_info['silhouette']:.3f} "
          f"within/between={overlap['improvement_factor']:.2f}×")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Путь к index.json от multipair батча")
    ap.add_argument("--out", required=True, help="Куда писать отчёты и графики")
    ap.add_argument("--analytics-root", default="/home/dev/trade/analytics")
    ap.add_argument("--top-n", type=int, default=50, help="Top-N фич из stages.json")
    ap.add_argument("--k", type=int, default=0, help="Фиксированное k (0=auto)")
    args = ap.parse_args()

    index = json.loads(Path(args.index).read_text())
    out_dir = Path(args.out)
    analytics_root = Path(args.analytics_root)

    for direction in ["ppr_long", "ppr_short", "stage1"]:
        print(f"\n=== {direction} ===")
        mat = load_pair_matrix(index, direction, analytics_root, top_n=args.top_n)
        if mat.empty:
            print("  Пустая матрица, пропуск")
            continue
        print(f"  Матрица: {mat.shape[0]} пар × {mat.shape[1]} фич")
        ci = cluster_pairs(mat, direction, out_dir, fixed_k=(args.k or None))
        if not ci:
            continue
        ov = overlap_analysis(mat, ci)
        write_report(direction, ci, ov, out_dir)


if __name__ == "__main__":
    main()
