"""
Исследование: согласуется ли ЦЕНОВАЯ корреляция пар с их поведением
по ТАРГЕТАМ (Target Lab) и по ФИЧАМ (Feature Lab)?

Гипотеза H1: пары, коррелирующие по цене, ведут себя похоже по таргетам и фичам.

Строит три матрицы попарного сходства N×N между парами:
  S_price   — Pearson по 1h log-доходностям (окно 2025).
  S_target  — сходство профилей self-predictability IC по 8 таргетам
              (return/sharpe/sortino/abs_return/atr_ratio/bb_width — семья DT).
  S_feature — cosine perm-FI-профилей (переиспользует готовый multipair-прогон).

Проверка:
  1. Mantel-тест (перестановочный) для price↔target, price↔feature, target↔feature.
  2. Кластерное согласие: 3 кластера по цене → ARI и within-vs-between для target/feature.
  3. Прямой scatter price_sim ↔ target_sim / feature_sim.

Запуск:
    cd /home/dev/trade/analytics && python3 pair_behavior_correlation_study.py
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr, pearsonr
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

# ── Конфигурация ─────────────────────────────────────────────────────────────
ANALYTICS = Path("/home/dev/trade/analytics")
USERDATA = Path("/home/dev/trade/user-data-ai")
DATA_DIR = USERDATA / "data" / "binance" / "futures"
FI_INDEX = ANALYTICS / "runs/feature_lab/multipair_20260523_115604/index.json"
FI_DIRECTION = "stage1"            # основное направление профиля важности
TIMERANGE = ("2025-01-01", "2026-01-01")
HORIZONS = (12, 24)
N_CLUSTERS = 3
N_PERM = 9999                       # перестановки Mantel
RNG = np.random.default_rng(42)


# ── Загрузка цен ─────────────────────────────────────────────────────────────
def load_close(pair_file: str) -> pd.Series:
    """Загружает close 1h за окно, возвращает Series с DatetimeIndex."""
    df = pd.read_feather(DATA_DIR / f"{pair_file}-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    df = df.loc[TIMERANGE[0]:TIMERANGE[1]]
    return df["close"]


# ── Таргеты: past/forward версии (эквив. target_lab.analyze_multipair) ────────
def _ret(close: pd.Series) -> pd.Series:
    return close.pct_change()


def past_sharpe(close: pd.Series, h: int) -> pd.Series:
    r = _ret(close)
    return r.rolling(h).mean() / r.rolling(h).std(ddof=1).replace(0, np.nan) * np.sqrt(h)


def fwd_sharpe(close: pd.Series, h: int) -> pd.Series:
    r = _ret(close)
    m = r.rolling(h).mean().shift(-h)
    s = r.rolling(h).std(ddof=1).shift(-h).replace(0, np.nan)
    return m / s * np.sqrt(h)


def past_sortino(close: pd.Series, h: int) -> pd.Series:
    r = _ret(close)
    dd = np.sqrt((np.minimum(r, 0.0) ** 2).rolling(h).mean()).replace(0, np.nan)
    return r.rolling(h).mean() / dd * np.sqrt(h)


def fwd_sortino(close: pd.Series, h: int) -> pd.Series:
    r = _ret(close)
    m = r.rolling(h).mean().shift(-h)
    dd = np.sqrt((np.minimum(r, 0.0) ** 2).rolling(h).mean().shift(-h)).replace(0, np.nan)
    return (m / dd * np.sqrt(h)).clip(-10, 10)


def vol(close: pd.Series, h: int) -> pd.Series:
    return _ret(close).rolling(h).std(ddof=1)


def bb_width(close: pd.Series, h: int = 20) -> pd.Series:
    ma = close.rolling(h).mean()
    sd = close.rolling(h).std(ddof=1)
    return (4 * sd / ma).replace([np.inf, -np.inf], np.nan)


def _ic(feature: pd.Series, target: pd.Series) -> float:
    """Spearman IC между past-фичой и forward-таргетом."""
    d = pd.concat([feature, target], axis=1).dropna()
    if len(d) < 200:
        return np.nan
    return float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])


def target_profile(close: pd.Series) -> dict[str, float]:
    """8-мерный профиль self-predictability IC (знаковый)."""
    prof: dict[str, float] = {}
    # направление: momentum(+)/reversal(-)
    for h in HORIZONS:
        prof[f"ic_ret_h{h}"] = _ic(close.pct_change(h), close.pct_change(h).shift(-h))
        prof[f"ic_sharpe_h{h}"] = _ic(past_sharpe(close, h), fwd_sharpe(close, h))
    prof["ic_sortino_h24"] = _ic(past_sortino(close, 24), fwd_sortino(close, 24))
    # магнитуда / волатильность (DT-семья)
    prof["ic_absret_h24"] = _ic(close.pct_change(24).abs(),
                                close.pct_change(24).abs().shift(-24))
    v = vol(close, 24)
    prof["ic_atrratio_h24"] = _ic(v / v.shift(24), v.shift(-24) / v)          # DT-A
    bw = bb_width(close, 20)
    prof["ic_bbwidth_h24"] = _ic(bw - bw.shift(24), bw.shift(-24) - bw)        # DT-D
    return prof


# ── Feature importance профили ───────────────────────────────────────────────
def load_fi_matrix(pairs_keep: set[str]) -> pd.DataFrame:
    """Возвращает DataFrame pair × feature (perm_scores, direction=stage1)."""
    index = json.loads(FI_INDEX.read_text())
    rows: dict[str, dict] = {}
    for pair, runs in index["pairs"].items():
        if pair not in pairs_keep or FI_DIRECTION not in runs:
            continue
        sj = ANALYTICS / runs[FI_DIRECTION] / "stages.json"
        if not sj.exists():
            continue
        perm = pd.Series(json.loads(sj.read_text()).get("perm_scores", {}))
        perm = perm[perm > 0]              # отрицательные = шум
        rows[pair] = perm.to_dict()
    return pd.DataFrame(rows).T.fillna(0.0)


# ── Матрицы сходства ─────────────────────────────────────────────────────────
def sim_from_profiles(mat: pd.DataFrame, l2: bool = False) -> pd.DataFrame:
    """Сходство между парами по матрице pair×feature.

    l2=True  → cosine (для FI-векторов).
    l2=False → Pearson профилей после z-score столбцов (для target-векторов).
    """
    if l2:
        X = normalize(mat.values, norm="l2")
        S = X @ X.T
    else:
        Z = (mat - mat.mean()) / mat.std(ddof=0).replace(0, np.nan)
        Z = Z.fillna(0.0).values
        S = np.corrcoef(Z)
    return pd.DataFrame(S, index=mat.index, columns=mat.index)


# ── Mantel-тест ──────────────────────────────────────────────────────────────
def mantel(A: np.ndarray, B: np.ndarray, n_perm: int = N_PERM) -> tuple[float, float]:
    """Корреляция двух симметричных матриц (Pearson верхних треугольников)
    с перестановочным p-value (двусторонний)."""
    iu = np.triu_indices_from(A, k=1)
    a, b = A[iu], B[iu]
    r_obs = pearsonr(a, b)[0]
    n = A.shape[0]
    count = 0
    for _ in range(n_perm):
        p = RNG.permutation(n)
        Bp = B[np.ix_(p, p)]
        r = pearsonr(a, Bp[iu])[0]
        if abs(r) >= abs(r_obs):
            count += 1
    return r_obs, (count + 1) / (n_perm + 1)


def cluster_labels(S: pd.DataFrame, k: int = N_CLUSTERS) -> np.ndarray:
    """Агломеративная кластеризация по матрице сходства (distance = 1 - S)."""
    D = 1.0 - S.values
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
    return model.fit_predict(D)


def within_between(S: pd.DataFrame, labels: np.ndarray) -> tuple[float, float]:
    """Средняя similarity внутри кластеров vs между (по разбиению labels)."""
    V = S.values
    iu = np.triu_indices_from(V, k=1)
    same = labels[iu[0]] == labels[iu[1]]
    return float(V[iu][same].mean()), float(V[iu][~same].mean())


# ── Визуализация ─────────────────────────────────────────────────────────────
def short(p: str) -> str:
    return p.replace("/USDT:USDT", "").replace("_USDT_USDT", "")


def plot_heatmaps(mats: dict[str, pd.DataFrame], order: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    for ax, (name, S) in zip(axes, mats.items()):
        M = S.loc[order, order]
        im = ax.imshow(M.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(name, fontsize=13)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([short(p) for p in order], fontsize=6, rotation=90)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([short(p) for p in order], fontsize=6)
        plt.colorbar(im, ax=ax, shrink=0.6)
    fig.suptitle("Матрицы сходства пар (порядок = ценовая кластеризация)", fontsize=15)
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    plt.close()


def plot_scatter(Sp: pd.DataFrame, St: pd.DataFrame, Sf: pd.DataFrame, out: Path) -> None:
    iu = np.triu_indices_from(Sp.values, k=1)
    p = Sp.values[iu]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (S, lab) in zip(axes, [(St, "target_sim"), (Sf, "feature_sim")]):
        y = S.values[iu]
        ax.scatter(p, y, s=10, alpha=0.4, color="#2196F3")
        r, pv = pearsonr(p, y)
        m, b = np.polyfit(p, y, 1)
        xs = np.array([p.min(), p.max()])
        ax.plot(xs, m * xs + b, color="#FF5722", lw=2)
        ax.set_xlabel("price_sim (corr доходностей)")
        ax.set_ylabel(lab)
        ax.set_title(f"price_sim ↔ {lab}\nPearson r={r:.3f}, p={pv:.1e}")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def plot_dendrograms(mats: dict[str, pd.DataFrame], out: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(16, 14))
    for ax, (name, S) in zip(axes, mats.items()):
        D = 1.0 - S.values
        np.fill_diagonal(D, 0.0)
        D = (D + D.T) / 2
        link = linkage(squareform(D, checks=False), method="average")
        dendrogram(link, labels=[short(p) for p in S.index], ax=ax,
                   color_threshold=0.7 * max(link[:, 2]))
        ax.set_title(name)
        ax.tick_params(axis="x", labelsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ANALYTICS / "runs" / f"pair_behavior_study_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # набор пар: feather ∩ FI-index
    feathers = {f.name.replace("-1h-futures.feather", "")
                for f in DATA_DIR.glob("*-1h-futures.feather")}
    fi_pairs = set(json.loads(FI_INDEX.read_text())["pairs"].keys())
    # имена FI — короткие (BTC), feather — длинные (BTC_USDT_USDT)
    name_map = {f: short(f) for f in feathers}
    keep_short = {name_map[f] for f in feathers} & fi_pairs
    pairs = sorted([f for f in feathers if name_map[f] in keep_short])
    print(f"Пар в анализе: {len(pairs)}")

    # ── E1: матрицы ──────────────────────────────────────────────────────────
    closes = {short(p): load_close(p) for p in pairs}
    pnames = sorted(closes.keys())

    # S_price
    ret = pd.DataFrame({p: np.log(closes[p]).diff() for p in pnames}).dropna(how="all")
    S_price = ret.corr(method="pearson").loc[pnames, pnames]

    # S_target
    tgt = pd.DataFrame({p: target_profile(closes[p]) for p in pnames}).T.loc[pnames]
    tgt.to_csv(out_dir / "target_ic_profiles.csv")
    S_target = sim_from_profiles(tgt, l2=False).loc[pnames, pnames]

    # S_feature
    fi_mat = load_fi_matrix(set(pnames))
    fi_pn = [p for p in pnames if p in fi_mat.index]
    S_feature_full = sim_from_profiles(fi_mat.loc[fi_pn], l2=True)

    # общий набор пар для честного Mantel (где есть все три)
    common = [p for p in pnames if p in fi_pn]
    Sp = S_price.loc[common, common]
    St = S_target.loc[common, common]
    Sf = S_feature_full.loc[common, common]
    print(f"Общий набор (все три матрицы): {len(common)} пар")

    for name, S in [("S_price", Sp), ("S_target", St), ("S_feature", Sf)]:
        S.to_csv(out_dir / f"{name}.csv")

    # ── E2: Mantel ───────────────────────────────────────────────────────────
    pairs_tests = [
        ("price ↔ target", Sp, St),
        ("price ↔ feature", Sp, Sf),
        ("target ↔ feature", St, Sf),
    ]
    mantel_res = []
    for label, A, B in pairs_tests:
        r, pv = mantel(A.values, B.values)
        mantel_res.append((label, r, pv))
        print(f"Mantel {label:<20} r={r:+.4f}  p={pv:.4f}")

    # ── E2: кластерное согласие ──────────────────────────────────────────────
    lab_p = cluster_labels(Sp)
    lab_t = cluster_labels(St)
    lab_f = cluster_labels(Sf)
    ari_pt = adjusted_rand_score(lab_p, lab_t)
    ari_pf = adjusted_rand_score(lab_p, lab_f)
    ari_tf = adjusted_rand_score(lab_t, lab_f)
    # within-vs-between target/feature по ЦЕНОВЫМ кластерам
    wt, bt = within_between(St, lab_p)
    wf, bf = within_between(Sf, lab_p)
    print(f"\nARI price/target={ari_pt:+.3f}  price/feature={ari_pf:+.3f}  target/feature={ari_tf:+.3f}")
    print(f"Ценовые кластеры → target within/between = {wt:.3f}/{bt:.3f} ({wt/bt if bt else float('nan'):.2f}×)")
    print(f"Ценовые кластеры → feature within/between = {wf:.3f}/{bf:.3f} ({wf/bf if bf else float('nan'):.2f}×)")

    # ── E3: визуализация ─────────────────────────────────────────────────────
    order = [common[i] for i in np.argsort(lab_p)]
    mats = {"S_price": Sp, "S_target": St, "S_feature": Sf}
    plot_heatmaps(mats, order, out_dir / "01_heatmaps.png")
    plot_scatter(Sp, St, Sf, out_dir / "02_scatter.png")
    plot_dendrograms(mats, out_dir / "03_dendrograms.png")

    # ── отчёт ────────────────────────────────────────────────────────────────
    lines = [
        f"# Pair behavior correlation study — {ts}",
        "",
        f"- Пар: {len(common)} (окно {TIMERANGE[0]}…{TIMERANGE[1]}, 1h)",
        f"- S_target: профиль self-predictability IC по {tgt.shape[1]} таргетам",
        f"- S_feature: cosine perm-FI ({FI_DIRECTION}), переиспользован multipair_20260523_115604",
        "",
        "## Mantel-тест (Pearson верхних треугольников, 9999 перестановок)",
        "",
        "| пара матриц | r | p-value |",
        "|---|---|---|",
    ]
    for label, r, pv in mantel_res:
        lines.append(f"| {label} | {r:+.4f} | {pv:.4f} |")
    lines += [
        "",
        "## Кластерное согласие (k=3)",
        "",
        f"- ARI price/target = **{ari_pt:+.3f}**",
        f"- ARI price/feature = **{ari_pf:+.3f}**",
        f"- ARI target/feature = **{ari_tf:+.3f}**",
        f"- Ценовые кластеры → target within/between = {wt:.3f}/{bt:.3f} (**{wt/bt:.2f}×**)",
        f"- Ценовые кластеры → feature within/between = {wf:.3f}/{bf:.3f} (**{wf/bf:.2f}×**)",
        "",
        "Интерпретация порога within/between: <1.3× структуры нет; 1.3–2.0× слабая; >2.0× осмысленно.",
        "",
        "## Состав ценовых кластеров",
    ]
    for cl in range(N_CLUSTERS):
        members = [common[i] for i in range(len(common)) if lab_p[i] == cl]
        lines.append(f"- Кластер {cl+1} ({len(members)}): {', '.join(members)}")
    (out_dir / "report.md").write_text("\n".join(lines))

    print(f"\n✅ Результаты: {out_dir}")


if __name__ == "__main__":
    main()
