"""
Анализ Feature Importance по всем v15 стратегиям.

Для каждой стратегии:
  - Сканит /root/freqtrade-ai/models/v15_<tag>/sub-train-<PAIR>_<ts>/
  - Извлекает FI из *--tp_long.html plotly HTML (bdata base64 + dtype f4)
  - Усредняет по всем парам и retrain итерациям
  - Сводит в матрицу strategy × feature × mean_importance

Выход: comprehensive markdown report с инсайтами.
"""
from __future__ import annotations
import argparse
import base64
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def extract_fi_from_html(html_path: Path) -> dict[str, float]:
    """Парсит plotly HTML, возвращает {feature_name: importance}."""
    text = html_path.read_text()
    # Plotly figure: "y":[features], "x":{"dtype":"f4","bdata":"..."}
    ym = list(re.finditer(r'"y":\s*(\[[^\]]+\])', text))
    if not ym:
        return {}
    # Берём первый plot (multi-output XGB → FI одинаковая для всех output)
    m = ym[0]
    try:
        feature_names = json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}
    nearby = text[max(0, m.start() - 2000):m.end() + 50]
    # Ищем x: { ... } блок
    xm = re.search(r'"x":\s*(\{[^{}]*\})', nearby)
    if not xm:
        return {}
    x_obj = xm.group(1)
    dt_m = re.search(r'"dtype":\s*"([^"]+)"', x_obj)
    bd_m = re.search(r'"bdata":\s*"([^"]+)"', x_obj)
    if not (dt_m and bd_m):
        return {}
    dtype = dt_m.group(1)
    bdata = bd_m.group(1)
    try:
        arr = np.frombuffer(base64.b64decode(bdata), dtype=dtype)
    except (ValueError, TypeError):
        return {}
    if len(arr) != len(feature_names):
        return {}
    return dict(zip(feature_names, arr.tolist()))


def scan_strategy(models_dir: Path, tag: str) -> tuple[pd.DataFrame, dict]:
    """
    Возвращает (DataFrame: pair_retrain × feature → fi, meta).
    """
    strat_dir = models_dir / tag
    if not strat_dir.exists():
        return pd.DataFrame(), {"error": "no model dir"}

    rows = {}
    sub_dirs = sorted(strat_dir.glob("sub-train-*"))
    for sd in sub_dirs:
        # Извлекаем PAIR и timestamp из имени папки
        m = re.match(r"sub-train-(.+?)_(\d+)$", sd.name)
        if not m:
            continue
        pair, ts = m.group(1), m.group(2)
        # Ищем .html (tp_long или tp_short — содержание FI идентично для multi-output)
        htmls = list(sd.glob("*--tp_long.html")) or list(sd.glob("*--tp_short.html"))
        if not htmls:
            continue
        fi = extract_fi_from_html(htmls[0])
        if fi:
            rows[f"{pair}_{ts}"] = fi

    if not rows:
        return pd.DataFrame(), {"sub_dirs": len(sub_dirs), "rows": 0}

    df = pd.DataFrame(rows).T.fillna(0.0)
    meta = {
        "n_runs": len(df),
        "n_features": len(df.columns),
        "n_pairs": len(set(idx.split("_")[0] for idx in df.index)),
    }
    return df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="/root/freqtrade-ai/models")
    ap.add_argument("--prefix", default="v15_")
    ap.add_argument("--out", default="/root/freqtrade-ai/sessions/v15_fi_analysis.md")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    strategies = sorted([
        d.name for d in models_dir.glob(f"{args.prefix}*") if d.is_dir()
    ])
    print(f"Найдено стратегий: {len(strategies)}")
    for s in strategies:
        print(f"  - {s}")

    # Для каждой стратегии: матрица + mean importance по фиче
    per_strategy_fi: dict[str, pd.Series] = {}
    metas: dict[str, dict] = {}

    for tag in strategies:
        df, meta = scan_strategy(models_dir, tag)
        if df.empty:
            print(f"  {tag}: пусто ({meta})")
            continue
        # Mean importance по всем runs (par × retrain)
        mean_fi = df.mean(axis=0).sort_values(ascending=False)
        per_strategy_fi[tag] = mean_fi
        metas[tag] = meta
        print(f"  {tag}: {meta['n_runs']} runs, {meta['n_features']} features, top: {mean_fi.index[0]} ({mean_fi.iloc[0]:.4f})")

    if not per_strategy_fi:
        print("Нет данных для анализа")
        return

    # ── Сводная матрица: feature × strategy → mean importance
    all_features = sorted(set().union(*[set(fi.index) for fi in per_strategy_fi.values()]))
    matrix = pd.DataFrame(index=all_features, columns=list(per_strategy_fi.keys()), dtype=float)
    for tag, fi in per_strategy_fi.items():
        for f, v in fi.items():
            matrix.loc[f, tag] = v
    matrix = matrix.fillna(0.0)

    # Сохраняем CSV для дальнейших исследований
    csv_path = Path(args.out).with_suffix(".csv")
    matrix.to_csv(csv_path)
    print(f"\n✅ Матрица сохранена: {csv_path}")

    # ── ИНСАЙТЫ ────────────────────────────────────────────────────────────

    # 1. Топ-N фич по каждой стратегии
    # 2. Универсальные фичи: высокие везде где встречаются
    # 3. Специфичные: топ только в 1-2 стратегиях
    # 4. Mark колонки: насколько важны
    # 5. Сравнение разных feature sets (rc/re/ga/<NA>)

    lines = [
        "# Feature Importance Analysis — v15 (все стратегии)",
        "",
        f"Проанализировано **{len(per_strategy_fi)} стратегий**.",
        "Все feature importance — из XGBoost `feature_importances_` (gain-based), сохранённые ",
        "через `plot_feature_importances` в FreqAI как plotly HTML.",
        "Значения усреднены по 31 паре × ~7 retrain итераций walk-forward.",
        "",
        "## Сводка по стратегиям",
        "",
        "| Strategy | Runs | Features | Top-1 | Top-2 | Top-3 |",
        "|---|---:|---:|---|---|---|",
    ]
    for tag in sorted(per_strategy_fi):
        fi = per_strategy_fi[tag]
        meta = metas[tag]
        top = [f"`{fi.index[i]}` ({fi.iloc[i]:.3f})" for i in range(min(3, len(fi)))]
        lines.append(f"| {tag} | {meta['n_runs']} | {meta['n_features']} | {top[0]} | {top[1] if len(top)>1 else ''} | {top[2] if len(top)>2 else ''} |")

    # 2. Универсальные фичи: которые попадают в top-5 ≥ половины стратегий
    feat_top5_count = defaultdict(int)
    for tag, fi in per_strategy_fi.items():
        for f in fi.head(5).index:
            feat_top5_count[f] += 1
    n_strats = len(per_strategy_fi)
    universal = sorted(
        [(f, c) for f, c in feat_top5_count.items() if c >= n_strats * 0.5],
        key=lambda x: -x[1]
    )
    lines += [
        "",
        f"## Универсальные фичи (top-5 в ≥{n_strats//2}/{n_strats} стратегиях)",
        "",
    ]
    if universal:
        lines.append("| Feature | Стратегий с top-5 | Средний FI там |")
        lines.append("|---|---:|---:|")
        for f, c in universal:
            avg_fi = np.mean([per_strategy_fi[t].get(f, 0) for t in per_strategy_fi if f in per_strategy_fi[t].index])
            lines.append(f"| `{f}` | {c}/{n_strats} | {avg_fi:.4f} |")
    else:
        lines.append("(нет фич которые попадают в top-5 у ≥50% стратегий — feature importance сильно зависит от feature set)")

    # 3. Специфичные: топ-3 только в 1 стратегии
    feat_top3_strats = defaultdict(list)
    for tag, fi in per_strategy_fi.items():
        for f in fi.head(3).index:
            feat_top3_strats[f].append(tag)
    specific = [(f, strats) for f, strats in feat_top3_strats.items() if len(strats) == 1]
    if specific:
        lines += [
            "",
            "## Специфичные фичи (top-3 ровно в 1 стратегии)",
            "",
            "| Feature | Уникальна для | FI |",
            "|---|---|---:|",
        ]
        for f, strats in sorted(specific, key=lambda x: -per_strategy_fi[x[1][0]].get(x[0], 0))[:20]:
            tag = strats[0]
            fi = per_strategy_fi[tag].get(f, 0)
            lines.append(f"| `{f}` | {tag} | {fi:.4f} |")

    # 4. Mark колонки
    mark_feats = [f for f in all_features if "mark" in f.lower()]
    if mark_feats:
        lines += [
            "",
            "## Mark колонки — насколько важны (sample_weight трюк)",
            "",
            "| Feature | Среднее FI по стратегиям где есть | Стратегии |",
            "|---|---:|---|",
        ]
        for mf in mark_feats:
            vals = [(tag, per_strategy_fi[tag].get(mf, 0)) for tag in per_strategy_fi if mf in per_strategy_fi[tag].index]
            if vals:
                avg = np.mean([v for _, v in vals])
                tags_csv = ", ".join(t for t, _ in vals[:5])
                if len(vals) > 5:
                    tags_csv += f" +{len(vals)-5} more"
                lines.append(f"| `{mf}` | {avg:.4f} | {tags_csv} |")

    # 5. Per-fset comparison: средний топ-5 для RC/RE/GA/ML
    fset_strats = defaultdict(list)
    for tag in per_strategy_fi:
        for fs in ("rc", "re", "ga"):
            if tag.endswith(f"_{fs}"):
                fset_strats[fs].append(tag)
                break

    lines += [
        "",
        "## Сравнение feature sets (rc / re / ga)",
        "",
        "Топ-10 фич усреднённо по всем паттернам внутри каждого fset:",
        "",
    ]
    for fs in ("rc", "re", "ga"):
        if fs not in fset_strats:
            continue
        # Усредняем mean_fi по всем стратегиям внутри fset
        combined = pd.concat([per_strategy_fi[t] for t in fset_strats[fs]], axis=1).fillna(0)
        avg = combined.mean(axis=1).sort_values(ascending=False)
        lines.append(f"### {fs.upper()} ({len(fset_strats[fs])} стратегий: {', '.join(fset_strats[fs])})")
        lines.append("")
        lines.append("| Feature | Avg FI |")
        lines.append("|---|---:|")
        for f, v in avg.head(10).items():
            lines.append(f"| `{f}` | {v:.4f} |")
        lines.append("")

    Path(args.out).write_text("\n".join(lines))
    print(f"✅ Отчёт сохранён: {args.out}")


if __name__ == "__main__":
    main()
