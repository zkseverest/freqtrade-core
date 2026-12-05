"""
Анализ Feature Importance: per-pair → between-pairs.
Реализация методологии из 06-feature-analyst.md → раздел
«Методология сравнения Feature Importance после обучения».

Запрет «средней температуры»: НЕ агрегируем медиану по всем парам × окнам.

Уровень 1 — внутри пары:
  Для каждой main_pair: медиана + std FI по её sub-train окнам.
  Топ-15 фичи пары. Подсветка `std/median > 0.5` (нестабильность).

Уровень 2 — между парами:
  Матрица присутствия «фича в топ-N у скольких пар».
  Устойчивая = ≥ 70% пар. Парная = 1-3 пары. Outlier = пара с уникальным топ-3.

Input: <identifier>.json от extract_fi_per_pair.py
  {pair: {window_ts: {feature: fi}}}

Output: markdown отчёт + CSV таблицы.

Usage:
  python3 fi_per_pair_analysis.py <input_dir> <output_md>
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev


TOP_N = 15
INSTABILITY_THRESHOLD = 0.5   # std/median, выше = нестабильно
ROBUST_PRESENCE_PCT = 0.70    # >= 70% пар = устойчивая фича


def base_name(feat: str) -> str:
    """Базовое имя фичи без _gen_<pair>_<tf> суффикса."""
    f = feat.replace("%-", "")
    if "_gen_" in f:
        return f.split("_gen_")[0]
    return f


def per_pair_stats(pair_data: dict[str, dict[str, float]]) -> list[tuple]:
    """Для одной пары: список (feature, median, std, std/med, n_windows).
       Отсортирован по median desc."""
    # feature -> list of values across windows
    per_feat: dict[str, list[float]] = defaultdict(list)
    for ts, fi_dict in pair_data.items():
        for f, v in fi_dict.items():
            per_feat[f].append(v)

    rows = []
    for f, vals in per_feat.items():
        med = median(vals)
        sd = stdev(vals) if len(vals) > 1 else 0.0
        ratio = sd / med if med > 0 else 0.0
        rows.append((f, med, sd, ratio, len(vals)))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def analyse_identifier(jpath: Path) -> dict:
    """Полный анализ одного identifier."""
    with open(jpath) as f:
        per_pair = json.load(f)

    pairs = sorted(per_pair.keys())

    # Уровень 1 — статистика по каждой паре
    pair_stats = {p: per_pair_stats(per_pair[p]) for p in pairs}

    # Уровень 2 — матрица присутствия в топ-N
    # feature -> set of pairs where it's in top-N
    feat_in_top: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for p in pairs:
        topN = pair_stats[p][:TOP_N]
        for rank, (f, med, sd, ratio, n) in enumerate(topN, 1):
            feat_in_top[f].append((p, rank))

    # Категория устойчивости
    n_pairs = len(pairs)
    feat_category: dict[str, dict] = {}
    for f, presence in feat_in_top.items():
        pct = len(presence) / n_pairs
        avg_rank = mean(rank for _, rank in presence)
        if pct >= ROBUST_PRESENCE_PCT:
            cat = "robust"
        elif len(presence) >= 4:
            cat = "moderate"
        elif len(presence) >= 2:
            cat = "narrow"
        else:
            cat = "outlier"
        feat_category[f] = {
            "n_pairs":  len(presence),
            "pct":      pct,
            "avg_rank": avg_rank,
            "category": cat,
            "pairs":    [p for p, _ in presence],
        }

    # Аномалии Уровень 1 — нестабильные топ-3 у пары
    unstable_top3 = []
    for p in pairs:
        for rank, (f, med, sd, ratio, n) in enumerate(pair_stats[p][:3], 1):
            if ratio > INSTABILITY_THRESHOLD and med > 0:
                unstable_top3.append({
                    "pair": p, "rank_in_pair": rank,
                    "feature": f, "median": med, "std": sd, "ratio": ratio,
                })

    # Аномалии Уровень 2 — пары с уникальным топ-3 (не пересекающимся с другими)
    pair_top3_features = {p: set(f for f, *_ in pair_stats[p][:3]) for p in pairs}
    outlier_pairs = []
    for p in pairs:
        top3 = pair_top3_features[p]
        # для каждой фичи: сколько других пар её имеют в топ-3
        intersect_counts = [
            sum(1 for op in pairs if op != p and f in pair_top3_features[op])
            for f in top3
        ]
        # если ни одна фича из топ-3 пары не встречается у ≥ 3 других пар
        if all(c < 3 for c in intersect_counts):
            outlier_pairs.append({
                "pair": p,
                "top3": list(top3),
                "shared_with_others": dict(zip(top3, intersect_counts)),
            })

    return {
        "identifier":    jpath.stem,
        "n_pairs":       n_pairs,
        "pair_stats":    pair_stats,
        "feat_category": feat_category,
        "unstable_top3": unstable_top3,
        "outlier_pairs": outlier_pairs,
    }


def format_markdown(results: list[dict], out_md: Path):
    """Рендер всех результатов в один markdown файл."""
    lines: list[str] = []

    lines.append("# v13 Feature Importance Analysis — per-pair → between-pairs\n")
    lines.append("**Методология:** 06-feature-analyst.md → раздел «Методология сравнения FI».\n")
    lines.append("- Уровень 1: per-pair (медиана + std/med по окнам). Подсветка `std/med > 0.5`.\n")
    lines.append("- Уровень 2: матрица присутствия в топ-15 у N пар. Устойчивая ≥70%.\n")
    lines.append("\n---\n")

    for r in results:
        lines.append(f"\n## {r['identifier']} ({r['n_pairs']} пар)\n")

        # Уровень 2 сводка — категории
        cat_counter = Counter(v["category"] for v in r["feat_category"].values())
        lines.append("### Категории фич\n")
        lines.append(f"- **Robust** (топ-15 у ≥70% пар): {cat_counter.get('robust', 0)}\n")
        lines.append(f"- **Moderate** (4+ пар): {cat_counter.get('moderate', 0)}\n")
        lines.append(f"- **Narrow** (2-3 пары): {cat_counter.get('narrow', 0)}\n")
        lines.append(f"- **Outlier** (1 пара): {cat_counter.get('outlier', 0)}\n")

        # Топ устойчивых фич
        robust_sorted = sorted(
            [(f, c) for f, c in r["feat_category"].items() if c["category"] in ("robust", "moderate")],
            key=lambda x: (-x[1]["n_pairs"], x[1]["avg_rank"])
        )[:20]
        lines.append("\n### Top-20 устойчивых фич (присутствие в топ-15 у ≥4 пар)\n")
        lines.append("| Базовое имя | n_pairs / total | % | avg_rank |\n")
        lines.append("|---|---:|---:|---:|\n")
        for f, info in robust_sorted:
            bn = base_name(f)
            lines.append(f"| `{bn}`{' ⚡' if 'gen_' in f and bn != f else ''} "
                        f"({f if bn != f.replace('%-','') else ''}) "
                        f"| {info['n_pairs']}/{r['n_pairs']} | {info['pct']*100:.0f}% | {info['avg_rank']:.1f} |\n")

        # Топ-3 у каждой пары
        lines.append(f"\n### Топ-3 FI по каждой паре (med ± std)\n")
        lines.append("| Pair | #1 (med ⟂ std/med) | #2 | #3 |\n")
        lines.append("|---|---|---|---|\n")
        for p in sorted(r["pair_stats"].keys()):
            top3 = r["pair_stats"][p][:3]
            cells = []
            for f, med, sd, ratio, n in top3:
                mark = " ⚠️" if ratio > INSTABILITY_THRESHOLD else ""
                bn = base_name(f)
                cells.append(f"`{bn}` ({med:.4f} ⟂ {ratio:.2f}{mark})")
            while len(cells) < 3:
                cells.append("—")
            lines.append(f"| **{p}** | {cells[0]} | {cells[1]} | {cells[2]} |\n")

        # Аномалии Уровень 1
        if r["unstable_top3"]:
            lines.append(f"\n### ⚠️ Нестабильные топ-3 фичи между окнами (std/med > {INSTABILITY_THRESHOLD})\n")
            lines.append("| Pair | rank | feature | median | std/med |\n")
            lines.append("|---|---:|---|---:|---:|\n")
            for u in r["unstable_top3"]:
                lines.append(f"| {u['pair']} | #{u['rank_in_pair']} | "
                            f"`{base_name(u['feature'])}` | {u['median']:.4f} | "
                            f"**{u['ratio']:.2f}** |\n")
        else:
            lines.append(f"\n_Нестабильных топ-3 фич нет (все std/med ≤ {INSTABILITY_THRESHOLD})._\n")

        # Аномалии Уровень 2
        if r["outlier_pairs"]:
            lines.append("\n### ⚠️ Пары с уникальным топ-3 (ни одна фича не пересекается с ≥3 других пар)\n")
            for op in r["outlier_pairs"]:
                lines.append(f"- **{op['pair']}**: топ-3 = "
                            f"{[base_name(f) for f in op['top3']]} "
                            f"(пересечения: {op['shared_with_others']})\n")
        else:
            lines.append("\n_Outlier-пар нет (топ-3 каждой пары хотя бы частично пересекается с другими)._\n")

        lines.append("\n---\n")

    out_md.write_text("".join(lines))
    print(f"Saved: {out_md}")


def main():
    if len(sys.argv) != 3:
        print("Usage: fi_per_pair_analysis.py <input_dir> <output_md>")
        sys.exit(1)
    in_dir = Path(sys.argv[1])
    out_md = Path(sys.argv[2])

    json_files = sorted(in_dir.glob("*.json"))
    if not json_files:
        print(f"No .json files in {in_dir}")
        sys.exit(1)

    print(f"Processing {len(json_files)} identifiers...")
    results = [analyse_identifier(jp) for jp in json_files]
    format_markdown(results, out_md)


if __name__ == "__main__":
    main()
