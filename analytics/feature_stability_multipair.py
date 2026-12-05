"""
Агрегатный анализ multipair FL прогонов.

Читает index.json от batch_run_fl_multipair_ppr.py:
  {pair: {stage1: path, ppr_long: path, ppr_short: path}}

Для каждой фичи считает по парам:
  - в скольких прогонах попала в TOP-N (separately для stage1, ppr_long, ppr_short)
  - средний perm-importance score
  - стабильность знака (positive ratio)

Выдаёт ranking фич + классификацию:
  - STABLE_BOTH       — топ в long И short в ≥60% пар → ядро модели
  - LONG_ONLY         — топ только в long в ≥60% пар, в short < 30%
  - SHORT_ONLY        — наоборот
  - ADVERSARIAL_DIR   — топ в long и short с противоположными знаками perm
  - NOISE             — топ в < 30% пар обоих направлений
  - STAGE1_TRAP       — топ в stage1 (no_mask) в ≥60% пар, но не в long/short → ловушка distributional shift

Запуск:
    python3 feature_stability_multipair.py \
        --index runs/feature_lab/multipair_<ts>/index.json \
        --out runs/feature_lab/multipair_<ts>/stability_report.md
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def load_stages(rel_path: str, analytics_root: Path) -> dict | None:
    """Загружает stages.json по относительному пути из index.json."""
    p = analytics_root / rel_path / "stages.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def collect_top_features(stages: dict, top_n: int = 20) -> pd.Series:
    """Возвращает Series: feature → perm score (только top_n по убыванию perm)."""
    perm = pd.Series(stages.get("perm_scores", {})).sort_values(ascending=False)
    return perm.head(top_n)


def aggregate(index: dict, analytics_root: Path, top_n: int = 20,
              stable_rate: float = 0.30, weak_rate: float = 0.20,
              dir_only_rate: float = 0.35, dir_only_excl: float = 0.20,
              trap_s1_rate: float = 0.45, trap_dir_max: float = 0.30) -> pd.DataFrame:
    """
    Главная агрегация.
    Возвращает DataFrame с колонками:
      feature | stage1_pairs | long_pairs | short_pairs |
      long_avg_perm | short_avg_perm | long_pos_ratio | short_pos_ratio | class
    """
    pairs = list(index["pairs"].keys())
    n_pairs = len(pairs)

    # feature → list of (pair, stage, perm)
    feature_data: dict[str, list[tuple[str, str, float]]] = defaultdict(list)

    for pair, runs in index["pairs"].items():
        for stage_key in ("stage1", "ppr_long", "ppr_short"):
            if stage_key not in runs:
                continue
            stages = load_stages(runs[stage_key], analytics_root)
            if stages is None:
                continue
            top = collect_top_features(stages, top_n=top_n)
            for feat, perm in top.items():
                feature_data[feat].append((pair, stage_key, float(perm)))

    # Сводим
    rows = []
    for feat, records in feature_data.items():
        s1 = [r[2] for r in records if r[1] == "stage1"]
        long_ = [r[2] for r in records if r[1] == "ppr_long"]
        short_ = [r[2] for r in records if r[1] == "ppr_short"]

        long_avg = float(pd.Series(long_).mean()) if long_ else 0.0
        short_avg = float(pd.Series(short_).mean()) if short_ else 0.0
        long_pos = sum(1 for x in long_ if x > 0) / len(long_) if long_ else 0.0
        short_pos = sum(1 for x in short_ if x > 0) / len(short_) if short_ else 0.0

        rows.append({
            "feature": feat,
            "stage1_pairs": len(s1),
            "long_pairs": len(long_),
            "short_pairs": len(short_),
            "long_avg_perm": long_avg,
            "short_avg_perm": short_avg,
            "long_pos_ratio": long_pos,
            "short_pos_ratio": short_pos,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["long_rate"] = df["long_pairs"] / n_pairs
    df["short_rate"] = df["short_pairs"] / n_pairs
    df["stage1_rate"] = df["stage1_pairs"] / n_pairs

    # Классификация (пороги откалиброваны под 36 пар с разной микроструктурой —
    # одна фича редко попадает в топ-20 у >50% пар, так что планки понижены).
    def classify(r) -> str:
        l = r["long_rate"]
        s = r["short_rate"]
        s1 = r["stage1_rate"]
        l_sign = r["long_pos_ratio"]
        s_sign = r["short_pos_ratio"]

        # 1. STAGE1_TRAP
        if s1 >= trap_s1_rate and l < trap_dir_max and s < trap_dir_max:
            return "STAGE1_TRAP"

        # 2. ADVERSARIAL_DIR / STABLE_BOTH
        if l >= stable_rate and s >= stable_rate:
            if l_sign >= 0.7 and s_sign <= 0.3:
                return "ADVERSARIAL_DIR"
            if l_sign <= 0.3 and s_sign >= 0.7:
                return "ADVERSARIAL_DIR"
            return "STABLE_BOTH"

        # 3. LONG_ONLY / SHORT_ONLY
        if l >= dir_only_rate and s < dir_only_excl:
            return "LONG_ONLY"
        if s >= dir_only_rate and l < dir_only_excl:
            return "SHORT_ONLY"

        # 4. WEAK_STABLE
        if l >= weak_rate and s >= weak_rate:
            return "WEAK_STABLE"

        return "NOISE"

    df["class"] = df.apply(classify, axis=1)

    # Композитный score: средний perm × (long_rate + short_rate)
    df["score"] = (df["long_avg_perm"] + df["short_avg_perm"]) / 2 * \
                  (df["long_rate"] + df["short_rate"]) / 2
    df = df.sort_values(["class", "score"], ascending=[True, False]).reset_index(drop=True)
    return df


def write_report(df: pd.DataFrame, n_pairs: int, out_path: Path,
                 index_path: str) -> None:
    """Markdown отчёт с рекомендованными feature sets."""
    classes_summary = df["class"].value_counts().to_dict()

    stable = df[df["class"] == "STABLE_BOTH"]["feature"].tolist()
    weak_stable = df[df["class"] == "WEAK_STABLE"]["feature"].tolist()
    long_only = df[df["class"] == "LONG_ONLY"]["feature"].tolist()
    short_only = df[df["class"] == "SHORT_ONLY"]["feature"].tolist()
    trap = df[df["class"] == "STAGE1_TRAP"]["feature"].tolist()
    adversarial = df[df["class"] == "ADVERSARIAL_DIR"]["feature"].tolist()

    lines = [
        "# Multipair Feature Stability Report",
        "",
        f"- Index: `{index_path}`",
        f"- Пар в анализе: **{n_pairs}**",
        "",
        "## Сводка классов",
        "",
        f"- 🟢 **STABLE_BOTH** (топ в long И short в ≥30% пар, согласованные знаки): **{classes_summary.get('STABLE_BOTH', 0)}**",
        f"- 🟢 **WEAK_STABLE** (топ в обоих в 20-30%): **{classes_summary.get('WEAK_STABLE', 0)}**",
        f"- 🟡 **LONG_ONLY** (топ в long ≥35%, short <20%): **{classes_summary.get('LONG_ONLY', 0)}**",
        f"- 🟡 **SHORT_ONLY** (топ в short ≥35%, long <20%): **{classes_summary.get('SHORT_ONLY', 0)}**",
        f"- 🔴 **ADVERSARIAL_DIR** (топ в обоих но с противоположными знаками): **{classes_summary.get('ADVERSARIAL_DIR', 0)}**",
        f"- 🔴 **STAGE1_TRAP** (топ в no_mask ≥45%, в обоих направлениях <30%): **{classes_summary.get('STAGE1_TRAP', 0)}**",
        f"- ⚪ **NOISE** (нестабильно): **{classes_summary.get('NOISE', 0)}**",
        "",
        "## Полная таблица",
        "",
        "| Feature | Class | S1 rate | Long rate | Short rate | L avg perm | S avg perm | L pos% | S pos% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['class']} | "
            f"{r['stage1_rate']:.0%} | {r['long_rate']:.0%} | {r['short_rate']:.0%} | "
            f"{r['long_avg_perm']:.5f} | {r['short_avg_perm']:.5f} | "
            f"{r['long_pos_ratio']:.0%} | {r['short_pos_ratio']:.0%} |"
        )

    lines += [
        "",
        "## Рекомендованные feature sets",
        "",
        f"### Для PPR_LONG модели ({len(stable) + len(long_only)} фич)",
        "```yaml",
        "features:",
    ]
    for f in stable + long_only:
        lines.append(f"  - {f}")
    lines += [
        "```",
        "",
        f"### Для PPR_SHORT модели ({len(stable) + len(short_only)} фич)",
        "```yaml",
        "features:",
    ]
    for f in stable + short_only:
        lines.append(f"  - {f}")
    lines += [
        "```",
        "",
        f"### 🔴 ИСКЛЮЧИТЬ — STAGE1_TRAP ({len(trap)} фич)",
        "Эти фичи топовые на all-bars прогоне, но не работают на PPR-барах в обоих направлениях.",
        "**Если бы делали отбор без mask — попали бы именно они.**",
        "",
    ]
    for f in trap:
        lines.append(f"- `{f}`")

    if adversarial:
        lines += [
            "",
            f"### 🔴 ADVERSARIAL_DIR ({len(adversarial)} фич) — работают в обе стороны с противоположными знаками",
            "Использовать только в одной модели, не в общей:",
            "",
        ]
        for f in adversarial:
            lines.append(f"- `{f}`")

    out_path.write_text("\n".join(lines))
    print(f"✅ {out_path}")
    print(f"   STABLE_BOTH={classes_summary.get('STABLE_BOTH', 0)}  "
          f"LONG_ONLY={classes_summary.get('LONG_ONLY', 0)}  "
          f"SHORT_ONLY={classes_summary.get('SHORT_ONLY', 0)}  "
          f"STAGE1_TRAP={classes_summary.get('STAGE1_TRAP', 0)}  "
          f"ADV={classes_summary.get('ADVERSARIAL_DIR', 0)}  "
          f"NOISE={classes_summary.get('NOISE', 0)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Путь к index.json от batch_run_fl_multipair_ppr.py")
    ap.add_argument("--out", required=True, help="Куда писать stability_report.md")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--analytics-root", default="/root/analytics")
    ap.add_argument("--stable-rate", type=float, default=0.30,
                    help="Минимальная доля пар для STABLE_BOTH (в обоих направлениях)")
    ap.add_argument("--weak-rate", type=float, default=0.20,
                    help="Минимальная доля для WEAK_STABLE")
    ap.add_argument("--dir-only-rate", type=float, default=0.35,
                    help="Минимальная доля для LONG_ONLY/SHORT_ONLY")
    ap.add_argument("--dir-only-excl", type=float, default=0.20,
                    help="Максимальная доля противоположного направления для LONG/SHORT_ONLY")
    ap.add_argument("--trap-s1-rate", type=float, default=0.45,
                    help="Минимальная доля в stage1 для STAGE1_TRAP")
    ap.add_argument("--trap-dir-max", type=float, default=0.30,
                    help="Максимальная доля в обоих направлениях для STAGE1_TRAP")
    args = ap.parse_args()

    index = json.loads(Path(args.index).read_text())
    analytics_root = Path(args.analytics_root)

    df = aggregate(
        index, analytics_root, top_n=args.top_n,
        stable_rate=args.stable_rate, weak_rate=args.weak_rate,
        dir_only_rate=args.dir_only_rate, dir_only_excl=args.dir_only_excl,
        trap_s1_rate=args.trap_s1_rate, trap_dir_max=args.trap_dir_max,
    )
    n_pairs = len(index["pairs"])
    write_report(df, n_pairs, Path(args.out), args.index)


if __name__ == "__main__":
    main()
