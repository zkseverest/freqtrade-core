"""
Кластеризация 31 пары по профилю важности фич.

Алгоритм:
  1. Строим матрицу pair × feature (perm importance) для каждой маски
  2. Нормализуем по парам (L2) чтобы убрать разный масштаб сигнала
  3. K-means кластеризация (k=3 по умолчанию, подбирается elbow-методом)
  4. Для каждого кластера: топ-фичи, рекомендуемые пары, стратегия

Запуск:
    cd /home/dev/trade/analytics
    python3 cluster_pairs.py --batch runs/feature_lab/batch_YYYYMMDD_HHMMSS_masks_13p
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# Метки категорий фич для интерпретации
FEATURE_GROUPS = {
    "trend": ["ema_spread", "ema_dist", "supertrend", "dmn", "adx"],
    "momentum": ["roc", "cci", "stoch", "willr", "rsi", "macd"],
    "regime": ["choppiness", "trend_strength", "vol_regime", "ret_kurt", "ret_skew",
               "hurst", "is_trending", "is_strong"],
    "volatility": ["bb_width", "gk_vol", "realized_vol", "atr", "parkinson"],
    "returns": ["logret", "cum_ret", "autocorr", "zscore"],
}

CLUSTER_COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800"]


def feat_group(feat_name: str) -> str:
    for grp, keywords in FEATURE_GROUPS.items():
        if any(kw in feat_name for kw in keywords):
            return grp
    return "other"


def load_matrix(csv_path: Path) -> pd.DataFrame:
    """
    Загружает CSV фич → возвращает матрицу pair × feature (только числа perm).
    Исключает агрегатные колонки frequency/median_perm/mean_perm.
    """
    df = pd.read_csv(csv_path, index_col=0)
    agg_cols = ["frequency", "median_perm", "mean_perm"]
    pair_cols = [c for c in df.columns if c not in agg_cols]
    # Транспонируем: строки = пары, колонки = фичи
    mat = df[pair_cols].T.fillna(0.0)
    # Убираем фичи с отрицательным средним (harmful features)
    mat = mat.loc[:, mat.mean() >= 0]
    return mat


def cluster_and_report(mat: pd.DataFrame, mask_name: str, out_dir: Path, n_clusters: int = 3):
    """Кластеризация матрицы pair × feature."""
    pairs = list(mat.index)
    features = list(mat.columns)

    if len(pairs) < 4:
        print(f"  Мало пар ({len(pairs)}), пропуск кластеризации")
        return {}

    # Нормализуем каждую пару на L2-норму (убираем масштаб сигнала)
    X = normalize(mat.values, norm="l2")

    # ── Elbow + Silhouette для выбора k ──────────────────────────────────────
    max_k = min(8, len(pairs) - 1)
    inertias, silhouettes = [], []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    best_k_sil = np.argmax(silhouettes) + 2  # offset: range starts at 2
    # Используем переданный n_clusters или best_k_sil
    k_use = n_clusters if n_clusters else best_k_sil

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(range(2, max_k + 1), inertias, "o-", color="#2196F3")
    axes[0].set_title("Elbow (inertia)")
    axes[0].set_xlabel("k")
    axes[1].plot(range(2, max_k + 1), silhouettes, "o-", color="#FF5722")
    axes[1].axvline(best_k_sil, color="gray", linestyle="--", alpha=0.5,
                    label=f"best k={best_k_sil}")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{mask_name}_elbow.png", dpi=100)
    plt.close()

    # ── K-means с выбранным k ─────────────────────────────────────────────────
    km = KMeans(n_clusters=k_use, random_state=42, n_init=20)
    labels = km.fit_predict(X)
    sil = silhouette_score(X, labels)

    # ── PCA для визуализации ──────────────────────────────────────────────────
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(10, 7))
    for cl in range(k_use):
        idx = np.where(labels == cl)[0]
        ax.scatter(coords[idx, 0], coords[idx, 1],
                   color=CLUSTER_COLORS[cl % len(CLUSTER_COLORS)],
                   s=120, zorder=3, label=f"Cluster {cl+1}")
        for i in idx:
            ax.annotate(pairs[i].replace("/USDT:USDT", ""),
                        (coords[i, 0], coords[i, 1]),
                        fontsize=8, ha="center", va="bottom",
                        xytext=(0, 6), textcoords="offset points")
    ax.set_xlabel(f"PC1 ({var[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({var[1]:.1%} var)")
    ax.set_title(f"Кластеризация пар — маска '{mask_name}'\n"
                 f"k={k_use}, silhouette={sil:.3f}, {len(pairs)} пар")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{mask_name}_clusters_pca.png", dpi=120)
    plt.close()

    # ── Иерархическая дендрограмма ────────────────────────────────────────────
    dist = pdist(X, metric="cosine")
    link = linkage(dist, method="ward")
    fig, ax = plt.subplots(figsize=(14, 5))
    dend = dendrogram(link, labels=[p.replace("/USDT:USDT", "") for p in pairs],
                      ax=ax, color_threshold=0.7 * max(link[:, 2]))
    ax.set_title(f"Дендрограмма пар — маска '{mask_name}'")
    ax.set_ylabel("Ward distance")
    plt.tight_layout()
    plt.savefig(out_dir / f"{mask_name}_dendrogram.png", dpi=120)
    plt.close()

    # ── Heatmap фич по парам ─────────────────────────────────────────────────
    # Топ-20 фич по суммарной важности
    top_feats = mat.sum().sort_values(ascending=False).head(20).index.tolist()
    mat_plot = mat[top_feats]

    # Сортируем пары по кластеру
    order = np.argsort(labels)
    mat_sorted = mat_plot.iloc[order]
    labels_sorted = labels[order]
    pairs_sorted = [pairs[i] for i in order]

    fig, ax = plt.subplots(figsize=(14, 9))
    im = ax.imshow(mat_sorted.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(top_feats)))
    ax.set_xticklabels([f.replace("__", "\n") for f in top_feats],
                       fontsize=7, rotation=45, ha="right")
    ax.set_yticks(range(len(pairs_sorted)))
    ax.set_yticklabels([p.replace("/USDT:USDT", "") for p in pairs_sorted], fontsize=8)
    plt.colorbar(im, ax=ax, shrink=0.6, label="Perm importance")

    # Цветные маркеры кластеров слева
    for i, cl in enumerate(labels_sorted):
        ax.add_patch(mpatches.FancyBboxPatch(
            (-2.5, i - 0.4), 2.0, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=CLUSTER_COLORS[cl % len(CLUSTER_COLORS)],
            transform=ax.transData, clip_on=False, zorder=5
        ))

    ax.set_title(f"Feature importance heatmap — маска '{mask_name}' (топ-20 фич)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{mask_name}_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close()

    # ── Отчёт по кластерам ───────────────────────────────────────────────────
    cluster_info = {}
    print(f"\n  Маска '{mask_name}': k={k_use}, silhouette={sil:.3f}")
    for cl in range(k_use):
        cl_pairs = [pairs[i] for i in range(len(pairs)) if labels[i] == cl]
        # Топ фичи кластера: среднее importance по парам кластера
        cl_mat = mat.loc[cl_pairs]
        top_cl = cl_mat.mean().sort_values(ascending=False).head(6)
        # Определяем доминирующую группу фич
        group_scores = {g: 0.0 for g in FEATURE_GROUPS}
        for feat, score in top_cl.items():
            g = feat_group(feat)
            group_scores[g] = group_scores.get(g, 0.0) + score
        dom_group = max(group_scores, key=group_scores.get)

        names = [p.replace("/USDT:USDT", "") for p in cl_pairs]
        print(f"\n  Кластер {cl+1} [{dom_group.upper()}] ({len(cl_pairs)} пар): {', '.join(names)}")
        print(f"    Топ фичи:")
        for feat, score in top_cl.items():
            print(f"      {feat:<40} {score:.5f}")

        cluster_info[cl + 1] = {
            "pairs": cl_pairs,
            "dom_group": dom_group,
            "top_features": top_cl.to_dict(),
        }

    return cluster_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, help="Папка батча с *_features_31p.csv")
    ap.add_argument("--k", type=int, default=3, help="Число кластеров (default=3)")
    args = ap.parse_args()

    batch_dir = Path(args.batch)
    out_dir = batch_dir / "clusters"
    out_dir.mkdir(exist_ok=True)

    all_cluster_info = {}

    for mask_name in ["ppr_any", "pinbar_any", "ppr_pinbar_any"]:
        csv = batch_dir / f"{mask_name}_features_31p.csv"
        if not csv.exists():
            print(f"⚠️  Файл не найден: {csv}, пропуск")
            continue
        print(f"\n{'='*60}")
        print(f"Кластеризация: {mask_name} ({csv.name})")
        mat = load_matrix(csv)
        print(f"  Матрица: {mat.shape[0]} пар × {mat.shape[1]} фич")
        info = cluster_and_report(mat, mask_name, out_dir, n_clusters=args.k)
        all_cluster_info[mask_name] = info

    # ── Финальный кросс-масковый отчёт ────────────────────────────────────────
    print(f"\n\n{'='*60}")
    print("ИТОГОВЫЕ РЕКОМЕНДАЦИИ ПО ПАРАМ")
    print(f"{'='*60}")

    # Для каждой пары: в каком кластере она оказалась по каждой маске
    all_pairs_set = set()
    for mask_info in all_cluster_info.values():
        for cl_data in mask_info.values():
            all_pairs_set.update(cl_data["pairs"])

    rows = []
    for pair in sorted(all_pairs_set):
        row = {"pair": pair.replace("/USDT:USDT", "")}
        for mask_name, mask_info in all_cluster_info.items():
            for cl_id, cl_data in mask_info.items():
                if pair in cl_data["pairs"]:
                    row[f"{mask_name}_cluster"] = f"C{cl_id}_{cl_data['dom_group'][:3].upper()}"
                    break
            else:
                row[f"{mask_name}_cluster"] = "—"
        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("pair")
    print(summary_df.to_string())
    summary_df.to_csv(out_dir / "pair_cluster_summary.csv")
    print(f"\nСохранено: {out_dir}/pair_cluster_summary.csv")
    print(f"Графики: {out_dir}/")


if __name__ == "__main__":
    main()
