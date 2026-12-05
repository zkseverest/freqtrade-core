import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def write_metrics(run_dir: Path, metrics: dict):
    """Write metrics dictionary to metrics.json"""
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

def plot_distribution(target: pd.Series, run_dir: Path):
    """Plot histogram of target distribution"""
    fig, ax = plt.subplots(figsize=(8, 4))
    target.dropna().hist(bins=100, ax=ax, edgecolor='black', alpha=0.7)
    ax.set_title("Target Distribution")
    ax.set_xlabel("Target Value")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(run_dir / "distribution.png", dpi=150)
    plt.close(fig)

def plot_equity(pnl: pd.Series, run_dir: Path):
    """Plot equity curve of oracle PnL"""
    if pnl is None or pnl.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    pnl.cumsum().plot(ax=ax, color='blue', linewidth=2)
    ax.set_title("Oracle Equity Curve")
    ax.set_ylabel("Cumulative PnL")
    ax.set_xlabel("Time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "oracle_equity.png", dpi=150)
    plt.close(fig)

def render_report(run_dir: Path, cfg: dict, metrics: dict, verdict: dict):
    """Render a markdown report with metrics and verdict"""
    md_lines = []
    md_lines.append(f"# Target Lab Report: {cfg.get('name', 'unnamed')}")
    md_lines.append("")
    md_lines.append(f"**Pair:** {cfg.get('pair', 'N/A')}  ")
    md_lines.append(f"**Timeframe:** {cfg.get('timeframe', 'N/A')}  ")
    md_lines.append(f"**Timerange:** {cfg.get('timerange', 'full')}  ")
    md_lines.append("")
    md_lines.append(f"## Decision: **{verdict.get('decision', 'UNKNOWN')}**")
    md_lines.append("")
    md_lines.append("## Metrics")
    md_lines.append("")
    md_lines.append("| Variant | Metric | Value | Threshold | Pass |")
    md_lines.append("|---------|--------|-------|-----------|------|")
    # For each variant, we need to extract metrics from the nested structure.
    # The metrics dict is expected to have a structure like:
    # {
    #   'variant_name': {
    #       'oracle': {'sharpe': ..., 'winrate': ...},
    #       'ic': ...,
    #       'stability': {'std_sharpe': ...},
    #       'tradability': {'median_capture': ...},
    #       ... other metrics ...
    #   },
    #   ...
    # }
    # However, the current cli.py runs each variant separately and stores metrics per variant?
    # Looking at the cli.py we will write later, it seems we run each variant and store metrics in a dict keyed by variant name.
    # For now, we'll assume metrics is a dict where keys are variant names and each value is a dict of metrics for that variant.
    # If metrics is not nested (i.e., only one variant), we'll treat it as a single variant with key 'default'.
    if not isinstance(metrics, dict) or not metrics:
        md_lines.append("| N/A | N/A | No metrics | N/A | N/A |")
    else:
        # Determine if metrics is nested per variant or flat (single variant)
        # We'll check if the first value is a dict and contains known metric keys.
        first_val = next(iter(metrics.values()))
        if isinstance(first_val, dict) and ('oracle' in first_val or 'ic' in first_val):
            # Nested per variant
            for variant_name, variant_metrics in metrics.items():
                oracle = variant_metrics.get('oracle', {})
                ic = variant_metrics.get('ic', np.nan)
                stability = variant_metrics.get('stability', {})
                tradability = variant_metrics.get('tradability', {})
                # Oracle Sharpe
                sharpe = oracle.get('sharpe', np.nan)
                winrate = oracle.get('winrate', np.nan)
                # Format values
                sharpe_str = f"{sharpe:.3f}" if not np.isnan(sharpe) else "nan"
                winrate_str = f"{winrate:.2%}" if not np.isnan(winrate) else "nan"
                ic_str = f"{ic:.4f}" if not np.isnan(ic) else "nan"
                stability_str = f"{stability.get('std_sharpe', np.nan):.3f}" if not np.isnan(stability.get('std_sharpe', np.nan)) else "nan"
                tradability_str = f"{tradability.get('median_capture', np.nan):.2%}" if not np.isnan(tradability.get('median_capture', np.nan)) else "nan"
                # Thresholds (from cli.py, we'll hardcode here for now, but ideally pass from config)
                thr_sharpe = "1.5/2.5"
                thr_winrate = "0.50/0.55"
                thr_ic = "0.02/0.04"
                thr_stability = "1.5/1.0"  # note: lower is better for stability
                thr_tradability = "0.25/0.40"
                # Pass/fail emojis (we'll compute based on thresholds from cli.py later, for now use placeholder)
                # We'll leave the pass column empty for now and fill in the verdict section.
                md_lines.append(f"| {variant_name} | Oracle Sharpe | {sharpe_str} | {thr_sharpe} | |")
                md_lines.append(f"| {variant_name} | Win Rate | {winrate_str} | {thr_winrate} | |")
                md_lines.append(f"| {variant_name} | IC | {ic_str} | {thr_ic} | |")
                md_lines.append(f"| {variant_name} | Stability σ | {stability_str} | {thr_stability} | |")
                md_lines.append(f"| {variant_name} | Tradability | {tradability_str} | {thr_tradability} | |")
                md_lines.append("| | | | | |")  # separator row
        else:
            # Flat metrics (single variant)
            variant_name = "default"
            oracle = metrics.get('oracle', {})
            ic = metrics.get('ic', np.nan)
            stability = metrics.get('stability', {})
            tradability = metrics.get('tradability', {})
            sharpe = oracle.get('sharpe', np.nan)
            winrate = oracle.get('winrate', np.nan)
            sharpe_str = f"{sharpe:.3f}" if not np.isnan(sharpe) else "nan"
            winrate_str = f"{winrate:.2%}" if not np.isnan(winrate) else "nan"
            ic_str = f"{ic:.4f}" if not np.isnan(ic) else "nan"
            stability_str = f"{stability.get('std_sharpe', np.nan):.3f}" if not np.isnan(stability.get('std_sharpe', np.nan)) else "nan"
            tradability_str = f"{tradability.get('median_capture', np.nan):.2%}" if not np.isnan(tradability.get('median_capture', np.nan)) else "nan"
            thr_sharpe = "1.5/2.5"
            thr_winrate = "0.50/0.55"
            thr_ic = "0.02/0.04"
            thr_stability = "1.5/1.0"
            thr_tradability = "0.25/0.40"
            md_lines.append(f"| {variant_name} | Oracle Sharpe | {sharpe_str} | {thr_sharpe} | |")
            md_lines.append(f"| {variant_name} | Win Rate | {winrate_str} | {thr_winrate} | |")
            md_lines.append(f"| {variant_name} | IC | {ic_str} | {thr_ic} | |")
            md_lines.append(f"| {variant_name} | Stability σ | {stability_str} | {thr_stability} | |")
            md_lines.append(f"| {variant_name} | Tradability | {tradability_str} | {thr_tradability} | |")
    md_lines.append("")
    md_lines.append("## Reasoning")
    for reason in verdict.get('reasoning', []):
        md_lines.append(f"- {reason}")
    md_lines.append("")
    md_lines.append("## Next Steps")
    for step in verdict.get('next_steps', []):
        md_lines.append(f"- {step}")
    md_lines.append("")
    md_lines.append("## Artifacts")
    md_lines.append("- distribution.png")
    md_lines.append("- oracle_equity.png")
    md_lines.append("- metrics.json")
    (run_dir / "verdict.md").write_text("\n".join(md_lines))