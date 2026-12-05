"""
Визуализации Feature Lab.
Все графики сохраняются в run_dir/plots/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_funnel(stages: dict, out_path: Path):
    """Воронка отбора: сколько фич осталось на каждом шаге."""
    steps = [
        ("Raw", stages.get("raw_count", 0)),
        ("After quality", len(stages.get("after_quality", []))),
        ("After corr", len(stages.get("after_corr", []))),
        ("After MI", len(stages.get("after_mi", []))),
        ("Final (perm)", len(stages.get("final_features", []))),
    ]
    labels, vals = zip(*steps)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(labels, vals, color=sns.color_palette("crest", len(vals)))
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.01, b.get_y() + b.get_height() / 2,
                str(v), va="center")
    ax.set_title("Feature selection funnel")
    ax.invert_yaxis()
    _save(fig, out_path)


def plot_corr_heatmap(X: pd.DataFrame, out_path: Path, title: str,
                      max_features: int = 60):
    """Корреляционная heatmap. Если фич > max — берём топ по дисперсии."""
    if X.empty:
        return
    if X.shape[1] > max_features:
        keep = X.var().sort_values(ascending=False).head(max_features).index
        X = X[keep]
    corr = X.corr()
    size = max(8, X.shape[1] * 0.25)
    fig, ax = plt.subplots(figsize=(size, size))
    sns.heatmap(
        corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
        cbar_kws={"shrink": 0.6}, ax=ax, xticklabels=True, yticklabels=True,
    )
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, out_path)


def plot_clustermap(X: pd.DataFrame, out_path: Path, max_features: int = 60):
    """Кластерограмма (dendrogram + heatmap) — главная картинка по мультиколлинеарности."""
    if X.empty or X.shape[1] < 3:
        return
    if X.shape[1] > max_features:
        keep = X.var().sort_values(ascending=False).head(max_features).index
        X = X[keep]
    corr = X.corr().fillna(0)
    size = max(8, X.shape[1] * 0.27)
    try:
        g = sns.clustermap(
            corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            figsize=(size, size), xticklabels=True, yticklabels=True,
        )
        g.ax_heatmap.tick_params(axis="x", rotation=90, labelsize=7)
        g.ax_heatmap.tick_params(axis="y", labelsize=7)
        g.fig.suptitle("Feature clustering by correlation", y=1.02)
        g.savefig(out_path, bbox_inches="tight")
        plt.close(g.fig)
    except Exception as e:
        print(f"clustermap failed: {e}")


def plot_pca(X: pd.DataFrame, y: pd.Series, out_path: Path):
    """PCA scatter (PC1 vs PC2 окрашен по таргету) + explained variance."""
    df = pd.concat([X, y.rename("__y__")], axis=1).dropna()
    if len(df) < 50 or df.shape[1] < 3:
        return
    Xs = StandardScaler().fit_transform(df.drop(columns="__y__"))
    n = min(10, Xs.shape[1])
    pca = PCA(n_components=n)
    comps = pca.fit_transform(Xs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sc = axes[0].scatter(
        comps[:, 0], comps[:, 1],
        c=df["__y__"], cmap="coolwarm", s=6, alpha=0.6,
    )
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].set_title("PCA projection (colored by target)")
    plt.colorbar(sc, ax=axes[0], label="target")

    cum = np.cumsum(pca.explained_variance_ratio_)
    axes[1].bar(range(1, len(cum) + 1), pca.explained_variance_ratio_,
                alpha=0.6, label="per-PC")
    axes[1].plot(range(1, len(cum) + 1), cum, "ro-", label="cumulative")
    axes[1].axhline(0.9, ls="--", color="gray", alpha=0.5)
    axes[1].set_xlabel("Component")
    axes[1].set_ylabel("Explained variance")
    axes[1].set_title("PCA explained variance")
    axes[1].legend()
    _save(fig, out_path)


def plot_importance_bars(scores: pd.Series, out_path: Path, title: str,
                         top_n: int = 30, color: str = "steelblue"):
    """Горизонтальный bar-chart топ-N фич по важности."""
    s = scores.dropna().sort_values(ascending=True).tail(top_n)
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(4, len(s) * 0.25)))
    ax.barh(s.index, s.values, color=color)
    ax.set_title(title)
    ax.set_xlabel("score")
    _save(fig, out_path)


def plot_mi_vs_perm(mi: pd.Series, perm: pd.Series, out_path: Path,
                    final_set: list):
    """
    2D ранкинг: ось X = MI, ось Y = Permutation.
    Финальные фичи — крупные красные точки с подписями.
    Хорошие фичи живут в правом верхнем углу.
    """
    common = mi.index.intersection(perm.index)
    if len(common) == 0:
        return
    fig, ax = plt.subplots(figsize=(9, 6.5))
    dropped_x = [mi[c] for c in common if c not in final_set]
    dropped_y = [perm[c] for c in common if c not in final_set]
    final_x = [mi[c] for c in common if c in final_set]
    final_y = [perm[c] for c in common if c in final_set]
    ax.scatter(dropped_x, dropped_y, s=25, color="lightgray", label="dropped")
    ax.scatter(final_x, final_y, s=60, color="crimson",
               label="final", edgecolor="black", zorder=5)
    for c in common:
        if c in final_set:
            ax.annotate(c, (mi[c], perm[c]), fontsize=7, alpha=0.8,
                        xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Mutual Information")
    ax.set_ylabel("Permutation importance")
    ax.set_title("MI vs Permutation importance")
    ax.legend()
    _save(fig, out_path)


def plot_vif(vif: pd.Series, out_path: Path):
    """VIF bar-chart с пороговыми линиями 5 / 10."""
    if vif.empty:
        return
    s = vif.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=True)
    if s.empty:
        return
    colors = ["green" if v < 5 else "orange" if v < 10 else "red" for v in s.values]
    fig, ax = plt.subplots(figsize=(8, max(4, len(s) * 0.3)))
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(5, ls="--", color="orange", alpha=0.6, label="VIF=5")
    ax.axvline(10, ls="--", color="red", alpha=0.6, label="VIF=10")
    ax.set_title("Variance Inflation Factor (multicollinearity)")
    ax.legend()
    _save(fig, out_path)


def plot_features_timeseries(df_price: pd.Series, X: pd.DataFrame,
                             features: list, out_path: Path, top: int = 6):
    """Цена + топ-N финальных фич синхронно во времени."""
    feats = [f for f in features if f in X.columns][:top]
    if not feats:
        return
    fig, axes = plt.subplots(len(feats) + 1, 1,
                             figsize=(12, 2.2 * (len(feats) + 1)),
                             sharex=True)
    axes[0].plot(df_price.index, df_price.values, color="black", lw=0.8)
    axes[0].set_title("Price")
    for ax, f in zip(axes[1:], feats):
        ax.plot(X.index, X[f].values, lw=0.7)
        ax.set_title(f, fontsize=9)
        ax.axhline(0, color="gray", lw=0.5, alpha=0.5)
    fig.tight_layout()
    _save(fig, out_path)


def plot_target_joint(X: pd.DataFrame, y: pd.Series, features: list,
                      out_dir: Path, top: int = 3):
    """Hexbin фича vs таргет — топ-3 финальных."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in features[:top]:
        if f not in X.columns:
            continue
        df = pd.concat([X[f], y.rename("target")], axis=1).dropna()
        if len(df) < 100:
            continue
        try:
            g = sns.jointplot(data=df, x=f, y="target", kind="hex",
                              height=5, cmap="viridis",
                              marginal_kws=dict(bins=40))
            g.fig.suptitle(f"{f} vs target", y=1.02)
            safe = f.replace('/', '_').replace('__', '_')
            g.savefig(out_dir / f"joint_{safe}.png", bbox_inches="tight")
            plt.close(g.fig)
        except Exception as e:
            print(f"joint plot failed for {f}: {e}")


def plot_group_survival(all_features: list, final_features: list,
                        out_path: Path):
    """Сколько фич в каждой группе выжило — кто реально работает."""
    def grp(name): return name.split("__")[0] if "__" in name else "other"
    total = pd.Series([grp(f) for f in all_features]).value_counts()
    survived = pd.Series([grp(f) for f in final_features]).value_counts()
    df = pd.DataFrame({"total": total, "survived": survived}).fillna(0).astype(int)
    df["rate"] = (df["survived"] / df["total"] * 100).round(1)
    df = df.sort_values("total", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["total"], width=0.4, label="total", color="lightgray")
    ax.bar(x + 0.2, df["survived"], width=0.4, label="survived", color="seagreen")
    for i, (t, s, r) in enumerate(zip(df["total"], df["survived"], df["rate"])):
        ax.text(i + 0.2, s + max(df["total"].max() * 0.01, 0.3),
                f"{r}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=30, ha="right")
    ax.set_title("Group survival rate")
    ax.legend()
    _save(fig, out_path)