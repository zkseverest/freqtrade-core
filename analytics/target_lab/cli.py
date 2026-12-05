import argparse
import importlib
import yaml
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

from target_lab.core.data import load_feather
from target_lab.core.tests import basic_stats, predictability, information_coefficient, stability_by_quarter
from target_lab.core.oracle import oracle_regression
from target_lab.core.tradability import fixed_horizon_capture
from target_lab.core.report import write_metrics, plot_distribution, plot_equity, render_report
from signals import resolve_mask

# Thresholds for decision making
THRESHOLDS = {
    "oracle_sharpe": (1.5, 2.5),   # (low, high) - higher better
    "winrate":       (0.50, 0.55),  # (low, high) - higher better
    "ic":            (0.02, 0.04),  # (low, high) - higher better (absolute value?)
    "stability_std": (1.5, 1.0),    # (low, high) - lower better (note: inverted)
    "tradability":   (0.25, 0.40),  # (low, high) - higher better
}

def verdict_from_metrics(metrics: dict) -> dict:
    """
    Determine verdict based on metrics and thresholds.
    Returns dict with decision, rows (for table), reasoning, next_steps.
    """
    rows = []
    reasoning = []
    passes = {}

    def check(name, value, lo, hi, higher_better=True, fmt="{:.3f}"):
        """Check if value passes thresholds, return emoji and bool."""
        if value != value:  # NaN
            verdict = "⚠️"; passed = False
        elif higher_better:
            if value > hi:
                verdict = "✅"; passed = True
            elif value > lo:
                verdict = "⚠️"; passed = False
            else:
                verdict = "❌"; passed = False
        else:  # lower better
            if value < hi:
                verdict = "✅"; passed = True
            elif value < lo:
                verdict = "⚠️"; passed = False
            else:
                verdict = "❌"; passed = False
        rows.append({
            "name": name,
            "value": fmt.format(value) if not (value != value) else "nan",
            "threshold": f"{lo}/{hi}",
            "pass": verdict
        })
        passes[name] = passed
        return passed

    # Oracle Sharpe
    oracle_sharpe = metrics.get('oracle', {}).get('sharpe', np.nan)
    check("Oracle Sharpe", oracle_sharpe, *THRESHOLDS["oracle_sharpe"])

    # Win Rate
    winrate = metrics.get('oracle', {}).get('winrate', np.nan)
    check("Win Rate", winrate, *THRESHOLDS["winrate"])

    # IC (absolute value? we'll use absolute)
    ic_val = metrics.get('ic', np.nan)
    # Use absolute value for IC threshold as sign may not matter
    check("IC", abs(ic_val), *THRESHOLDS["ic"])

    # Stability (lower is better)
    stability_std = metrics.get('stability', {}).get('std_sharpe', np.nan)
    check("Stability σ(Sharpe)", stability_std, *THRESHOLDS["stability_std"], higher_better=False)

    # Tradability
    tradability = metrics.get('tradability', {}).get('median_capture', np.nan)
    check("Tradability", tradability, *THRESHOLDS["tradability"])

    # Determine decision based on passes
    # Required: Oracle Sharpe, Stability, IC
    # Nice to have: Tradability OR Win Rate
    required_pass = passes.get("Oracle Sharpe", False) and passes.get("Stability σ(Sharpe)", False) and passes.get("IC", False)
    nice_pass = passes.get("Tradability", False) or passes.get("Win Rate", False)

    if required_pass and nice_pass:
        decision = "MODEL_LAB"
        next_steps = [
            "Перейти к Feature Lab для построения признаков",
            "Обучить базовую модель LightGBMRegressorMultiTarget",
            "Провести walk-forward валидацию"
        ]
    elif sum(passes.values()) >= 2:  # at least 2 metrics pass
        decision = "REWORK"
        next_steps = [
            "Изменить горизонт (±50%)",
            "Нормализовать таргет на ATR или волатильность",
            "Рассмотреть переход к классификации (triple-barrier)"
        ]
    else:
        decision = "ARCHIVE"
        next_steps = [
            "Сохранить идею в архив, текущая гипотеза не подтверждена",
            "Поискать альтернативные источники сигнала",
            "Рассмотреть комбинацию с другими индикаторами"
        ]

    # Build reasoning list from rows
    reasoning = [f"{r['name']}: {r['value']} vs {r['threshold']} → {r['pass']}" for r in rows]

    return {
        "decision": decision,
        "rows": rows,
        "reasoning": reasoning,
        "next_steps": next_steps
    }

def run_single_variant(df: pd.DataFrame, variant_name: str, target_params: dict, cfg: dict, run_dir_base: Path):
    """Run evaluation for a single variant and save results to run_dir_base / variant_name."""
    # Import the target module
    mod = importlib.import_module(f"target_lab.targets.{cfg['target_module']}")
    # Compute target
    target = mod.compute(df, **target_params)
    # Compute reference feature for IC
    feature = mod.reference_feature(df, **target_params)

    # Применяем маску: метрики считаем только на барах где паттерн активен.
    # target.where(mask) → NaN на барах вне паттерна; все метрики работают на non-NaN.
    mask_spec = cfg.get("mask")
    if mask_spec:
        mask = resolve_mask(mask_spec, df)
        target = target.where(mask)
        feature = feature.where(mask)
        active_bars = int(mask.sum())
        total_bars = len(mask)
        print(f"   Mask '{mask_spec}': {active_bars}/{total_bars} баров ({100*active_bars/total_bars:.1f}%)")
    
    # Determine periods per year based on timeframe
    timeframe = cfg['timeframe']
    periods_per_year_map = {
        '1m': 24*60*365,
        '5m': 288*365,
        '15m': 96*365,
        '1h': 24*365,
        '4h': 6*365,
        '12h': 2*365,
        '1d': 365
    }
    periods_per_year = periods_per_year_map.get(timeframe, 24*365)
    
    # Oracle backtest
    oracle = oracle_regression(
        df, target, 
        horizon=target_params.get('horizon', 8),
        fee=cfg.get('fee', 0.0005),
        periods_per_year=periods_per_year
    )
    
    # Calculate metrics
    metrics = {
        "stats": basic_stats(target),
        "predictability": predictability(target),
        "ic": information_coefficient(feature, target),
        "oracle": {k: v for k, v in oracle.items() if k != "pnl"},
        "stability": stability_by_quarter(oracle["pnl"], periods_per_year),
        "tradability": fixed_horizon_capture(df, target, target_params.get('horizon', 8))
    }
    
    # Get verdict
    verdict = verdict_from_metrics(metrics)
    
    # Create variant-specific run directory
    run_dir = run_dir_base / variant_name
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save outputs
    write_metrics(run_dir, metrics)
    plot_distribution(target, run_dir)
    plot_equity(oracle["pnl"], run_dir)
    render_report(run_dir, {**cfg, 'name': f"{cfg.get('name', 'unnamed')}_{variant_name}"}, metrics, verdict)
    
    return metrics, verdict, run_dir

def run(config_path: str):
    """Main entry point."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    
    # Load data once
    df = load_feather(
        cfg["userdata_dir"], 
        cfg["exchange"], 
        cfg["pair"], 
        cfg["timeframe"], 
        cfg.get("candle_type", "futures"),
        cfg.get("timerange")
    )
    
    # Create base run directory with timestamp
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_run_dir = Path("runs/target_lab") / f"{stamp}_{cfg.get('name', 'run')}"
    base_run_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each variant
    variants = cfg.get('variants', [{'name': 'default', 'target_params': {}}])
    all_results = {}
    for variant in variants:
        variant_name = variant.get('name', 'default')
        target_params = variant.get('target_params', {})
        metrics, verdict, run_dir = run_single_variant(df, variant_name, target_params, cfg, base_run_dir)
        all_results[variant_name] = {
            'metrics': metrics,
            'verdict': verdict,
            'run_dir': run_dir
        }
        print(f"✅ Variant {variant_name}: {verdict['decision']}")
    
    # Also create a summary report? For now, just indicate completion.
    print(f"\nAll variants processed. Results in: {base_run_dir}")

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.add_argument("--config", required=True, help="Path to config yaml")
    args = parser.parse_args()
    
    if args.cmd == "run":
        run(args.config)

if __name__ == "__main__":
    main()