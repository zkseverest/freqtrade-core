"""
Запись отчётов Feature Lab: stages.json, selected_features.yaml, report.md.
"""
import json
from pathlib import Path
import yaml


# Пороги для финального вердикта
THRESHOLDS = {
    "min_count": 8,         # минимум финальных фич
    "rework_count": 4,      # >= для REWORK
    "top_perm": 0.005,      # топ permutation importance
    "rework_perm": 0.001,
    "max_vif": 10.0,        # max VIF на финальных
}


def verdict_from_stages(stages: dict) -> dict:
    """Решение MODEL_LAB / REWORK / ARCHIVE по финальным метрикам."""
    final = stages.get("final_features", [])
    perm_scores = stages.get("perm_scores", {})
    mi_scores = stages.get("mi_scores", {})
    vif = stages.get("vif", {})

    count = len(final)
    top_perm = max([perm_scores.get(f, 0) for f in final], default=0)
    top_mi = max([mi_scores.get(f, 0) for f in final], default=0)
    finite_vif = [v for v in vif.values() if isinstance(v, (int, float)) and v == v and v != float("inf")]
    max_vif = max(finite_vif) if finite_vif else 0

    if (count >= THRESHOLDS["min_count"]
            and top_perm > THRESHOLDS["top_perm"]
            and max_vif < THRESHOLDS["max_vif"]):
        decision = "MODEL_LAB"
        next_steps = [
            "Передать selected_features.yaml в Model Lab",
            "Зафиксировать список фич и таргет в FreqAI стратегии",
            "Запустить walk-forward валидацию",
        ]
    elif count >= THRESHOLDS["rework_count"] or top_perm > THRESHOLDS["rework_perm"]:
        decision = "REWORK"
        next_steps = [
            "Добавить группу фич (microstructure / regime / derivatives)",
            "Снизить corr_threshold до 0.90 для большего разнообразия",
            "Увеличить mi_top_n до 50",
            "Попробовать use_reduced=false (сырые фичи без PCA)",
        ]
    else:
        decision = "ARCHIVE"
        next_steps = [
            "Таргет, возможно, непредсказуем текущим пулом фич",
            "Вернуться в Target Lab — пересмотреть гипотезу",
            "Попробовать другой горизонт или нормализацию",
        ]

    return {
        "decision": decision,
        "count": count,
        "top_perm": top_perm,
        "top_mi": top_mi,
        "max_vif": max_vif,
        "next_steps": next_steps,
    }


def write_outputs(run_dir: Path, cfg: dict, stages: dict, target_info: dict):
    """Сохраняет stages.json + selected_features.yaml + report.md."""
    (run_dir / "stages.json").write_text(
        json.dumps(stages, indent=2, default=str)
    )

    selected = {
        "name": cfg["name"],
        "pair": cfg["pair"],
        "timeframe": cfg["timeframe"],
        "timerange": cfg.get("timerange"),
        "target": target_info,
        "features": stages["final_features"],
    }
    (run_dir / "selected_features.yaml").write_text(
        yaml.safe_dump(selected, sort_keys=False, allow_unicode=True)
    )

    verdict = verdict_from_stages(stages)

    md = [f"# Feature Lab: {cfg['name']}\n"]
    md.append(f"**Target:** `{target_info['module']}` {target_info.get('params', {})}")
    md.append(f"**Pair:** `{cfg['pair']}` | **TF:** `{cfg['timeframe']}` | **Range:** `{cfg.get('timerange', '-')}`")
    md.append(f"**Decision:** **{verdict['decision']}**\n")

    md.append("## Pipeline funnel\n")
    md.append(f"- Raw features: **{stages.get('raw_count', 0)}**")
    md.append(f"- After quality filter: **{len(stages.get('after_quality', []))}**")
    md.append(f"- After correlation prune: **{len(stages.get('after_corr', []))}**")
    md.append(f"- After MI top-N: **{len(stages.get('after_mi', []))}**")
    md.append(f"- After permutation importance: **{len(stages.get('final_features', []))}**\n")

    md.append("## Final features (ranked by permutation importance)\n")
    md.append("| # | Feature | Perm | MI |")
    md.append("|---|---|---|---|")
    for i, f in enumerate(stages["final_features"], 1):
        p = stages["perm_scores"].get(f, 0)
        m = stages["mi_scores"].get(f, 0)
        md.append(f"| {i} | `{f}` | {p:.5f} | {m:.4f} |")

    if stages.get("vif"):
        md.append("\n## VIF (multicollinearity)\n")
        md.append("| Feature | VIF |")
        md.append("|---|---|")
        for f, v in sorted(stages["vif"].items(),
                           key=lambda x: -(x[1] if x[1] == x[1] else 0)):
            if v != v:
                flag = " —"; val = "nan"
            elif v == float("inf"):
                flag = " ⛔"; val = "∞"
            elif v > 10:
                flag = " ❌"; val = f"{v:.2f}"
            elif v > 5:
                flag = " ⚠️"; val = f"{v:.2f}"
            else:
                flag = " ✅"; val = f"{v:.2f}"
            md.append(f"| `{f}` | {val}{flag} |")

    md.append("\n## Decision\n")
    md.append(f"**{verdict['decision']}** — final={verdict['count']}, "
              f"top_perm={verdict['top_perm']:.5f}, "
              f"top_mi={verdict['top_mi']:.4f}, "
              f"max_vif={verdict['max_vif']:.2f}\n")
    md.append("**Next steps:**")
    for step in verdict["next_steps"]:
        md.append(f"- {step}")

    md.append("\n## Visualizations\n")
    plots = [
        ("Funnel", "plots/01_funnel.png"),
        ("Group survival", "plots/02_group_survival.png"),
        ("Correlation before pruning", "plots/03_corr_before.png"),
        ("Correlation after pruning", "plots/04_corr_after.png"),
        ("Cluster map (multicollinearity)", "plots/05_clustermap.png"),
        ("PCA projection", "plots/06_pca.png"),
        ("Mutual Information top-30", "plots/07_mi_top.png"),
        ("Permutation importance top-30", "plots/08_perm_top.png"),
        ("MI vs Permutation", "plots/09_mi_vs_perm.png"),
        ("VIF", "plots/10_vif.png"),
        ("Features time series", "plots/11_features_timeseries.png"),
    ]
    for title, path in plots:
        full = run_dir / path
        if full.exists():
            md.append(f"### {title}\n![{title}]({path})\n")

    # Hexbin фичи vs таргет
    joints = sorted((run_dir / "plots").glob("joint_*.png"))
    if joints:
        md.append("### Feature vs Target (hexbin)\n")
        for jp in joints:
            md.append(f"![{jp.stem}](plots/{jp.name})\n")

    (run_dir / "report.md").write_text("\n".join(md))