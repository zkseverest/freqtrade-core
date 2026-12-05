"""
Сравнение результатов двух Feature Lab прогонов (Stage 1 no mask vs Stage 2 paттерн).

Классификация фич:
  - UNIVERSAL  — в топе обоих прогонов, тот же знак perm. Безопасно использовать.
  - SPECIFIC   — только в топе Stage 2 (паттерн-специфичная). Безопасно использовать.
  - ADVERSARIAL — в топе Stage 1, но в Stage 2 либо отсутствует, либо противоположный знак.
                  Не использовать — модель деградирует на паттерн-барах.
  - WEAK       — отсутствует в обоих топах. Игнорируется.

Это упрощённый аналог dual-диагностики (которая требует доработки core/pipeline.py).

Запуск:
    python3 analytics/feature_overlap.py \
        --stage1 runs/feature_lab/<stage1_dir>/stages.json \
        --stage2 runs/feature_lab/<stage2_dir>/stages.json \
        --out runs/feature_lab/<session>/overlap.md
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd


def load_stages(path: str | Path) -> dict:
    """Загружает stages.json одного FL прогона."""
    return json.loads(Path(path).read_text())


def classify_features(s1: dict, s2: dict, top_n: int = 20) -> pd.DataFrame:
    """
    Сравнивает топы permutation importance двух прогонов.
    Возвращает DataFrame с колонками: feature, s1_perm, s2_perm, s1_rank, s2_rank, class.
    """
    p1 = pd.Series(s1.get("perm_scores", {})).sort_values(ascending=False)
    p2 = pd.Series(s2.get("perm_scores", {})).sort_values(ascending=False)

    top1 = set(p1.head(top_n).index)
    top2 = set(p2.head(top_n).index)
    all_feats = top1 | top2

    rows = []
    for f in all_feats:
        v1 = float(p1.get(f, 0.0))
        v2 = float(p2.get(f, 0.0))
        r1 = int(p1.index.get_loc(f)) + 1 if f in p1.index else None
        r2 = int(p2.index.get_loc(f)) + 1 if f in p2.index else None

        in1 = f in top1
        in2 = f in top2

        if in1 and in2:
            # Знак сравниваем по permutation (положительный = снижает score при пермутации = важен)
            same_sign = (v1 > 0) == (v2 > 0)
            cls = "UNIVERSAL" if same_sign else "ADVERSARIAL"
        elif in2 and not in1:
            cls = "SPECIFIC"
        elif in1 and not in2:
            # В топе Stage 1, но на паттерн-барах не работает
            cls = "ADVERSARIAL"
        else:
            cls = "WEAK"

        rows.append({
            "feature": f,
            "s1_perm": v1,
            "s2_perm": v2,
            "s1_rank": r1,
            "s2_rank": r2,
            "class": cls,
        })

    df = pd.DataFrame(rows).sort_values(
        ["class", "s2_perm"], ascending=[True, False]
    ).reset_index(drop=True)
    return df


def write_report(df: pd.DataFrame, out_path: str | Path,
                 s1_path: str, s2_path: str) -> None:
    """Markdown отчёт + рекомендация финального feature_set."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_univ = (df["class"] == "UNIVERSAL").sum()
    n_spec = (df["class"] == "SPECIFIC").sum()
    n_adv = (df["class"] == "ADVERSARIAL").sum()

    recommended = df[df["class"].isin(["UNIVERSAL", "SPECIFIC"])][
        "feature"
    ].tolist()

    lines = [
        "# Feature Overlap: Stage 1 (no mask) vs Stage 2 (PPR)",
        "",
        f"- Stage 1: `{s1_path}`",
        f"- Stage 2: `{s2_path}`",
        "",
        "## Сводка",
        "",
        f"- **UNIVERSAL** (в топе обоих, тот же знак): **{n_univ}** — безопасно использовать",
        f"- **SPECIFIC** (только в топе Stage 2): **{n_spec}** — паттерн-специфичные, безопасно использовать",
        f"- **ADVERSARIAL** (в топе Stage 1 но не в Stage 2 или противоположный знак): **{n_adv}** — НЕ использовать",
        "",
        "## Таблица",
        "",
        "| Feature | Class | S1 perm | S2 perm | S1 rank | S2 rank |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['class']} | "
            f"{r['s1_perm']:.5f} | {r['s2_perm']:.5f} | "
            f"{r['s1_rank'] or '-'} | {r['s2_rank'] or '-'} |"
        )

    lines += [
        "",
        "## Рекомендованный финальный feature_set",
        "",
        f"Всего: **{len(recommended)}** фич (UNIVERSAL + SPECIFIC)",
        "",
        "```yaml",
        "features:",
    ]
    for f in recommended:
        lines.append(f"  - {f}")
    lines.append("```")

    out.write_text("\n".join(lines))
    print(f"✅ {out}")
    print(f"   UNIVERSAL={n_univ}  SPECIFIC={n_spec}  ADVERSARIAL={n_adv}")
    print(f"   Рекомендовано фич для модели: {len(recommended)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True, help="Путь к stages.json Stage 1 (no mask)")
    ap.add_argument("--stage2", required=True, help="Путь к stages.json Stage 2 (с mask)")
    ap.add_argument("--out", required=True, help="Путь к итоговому overlap.md")
    ap.add_argument("--top-n", type=int, default=20,
                    help="Глубина топа для сравнения (default 20)")
    args = ap.parse_args()

    s1 = load_stages(args.stage1)
    s2 = load_stages(args.stage2)
    df = classify_features(s1, s2, top_n=args.top_n)
    write_report(df, args.out, args.stage1, args.stage2)


if __name__ == "__main__":
    main()
