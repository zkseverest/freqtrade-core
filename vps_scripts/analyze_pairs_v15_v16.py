"""
Per-pair анализ всех v15/v16 backtest zip.
Анализы:
  1. Для каждого бэктеста — пары с profit_total_pct > 10%
  2. Топ-10 устойчивых пар: чаще всего прибыль > 0 И PF > 1.4
"""
from __future__ import annotations
import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd


def load_backtest_data(zip_path: Path) -> tuple[str, str, list]:
    """Возвращает (strategy_class, identifier, results_per_pair)."""
    identifier = None
    s_name = None
    rpp = []
    with zipfile.ZipFile(zip_path) as zf:
        # 1. Main result JSON
        json_main = [n for n in zf.namelist()
                     if n.endswith(".json") and "config" not in n and "meta" not in n]
        if not json_main:
            return None, None, []
        with zf.open(json_main[0]) as f:
            d = json.load(f)
        if "strategy" in d and d["strategy"]:
            s_name = list(d["strategy"].keys())[0]
            rpp = d["strategy"][s_name].get("results_per_pair", [])

        # 2. Config JSON → freqai.identifier (уникальный для каждого нашего конфига)
        cfg_files = [n for n in zf.namelist() if n.endswith("_config.json")]
        if cfg_files:
            with zf.open(cfg_files[0]) as f:
                cfg = json.load(f)
            identifier = cfg.get("freqai", {}).get("identifier")

    return s_name, identifier, rpp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bt-dir", default="/root/freqtrade-ai/backtest_results")
    ap.add_argument("--prefix", default="PPRFreqAI_v1",
                    help="Префикс strategy class для фильтрации (default v15+v16)")
    ap.add_argument("--out-dir", default="/root/freqtrade-ai/sessions/pair_analysis")
    args = ap.parse_args()

    bt_dir = Path(args.bt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Собираем все runs — ключ = identifier (или strategy_name если identifier нет)
    # Только наши: identifier начинается с 'v15_' или 'v16_'
    strategy_results = {}  # tag -> (zip_stem, rpp)

    for zp in sorted(bt_dir.glob("backtest-result-*.zip")):
        try:
            s_name, identifier, rpp = load_backtest_data(zp)
            if not s_name or not s_name.startswith(args.prefix):
                continue
            # Фильтр по identifier (наши матрицы v15/v16)
            tag = identifier or s_name
            if not (tag.startswith("v15_") or tag.startswith("v16_")):
                continue
            # Исключаем smoke/wide/compact (не часть полных матриц)
            if tag in ("v15_compact", "v15_wide") or "smoke" in tag:
                continue
            # Берём ПОСЛЕДНИЙ запуск с данным identifier
            strategy_results[tag] = (zp.stem, rpp)
        except Exception as e:
            print(f"  {zp.name}: error {e}")

    print(f"Найдено уникальных прогонов (по identifier): {len(strategy_results)}")
    for s in sorted(strategy_results):
        zp_stem, rpp = strategy_results[s]
        pairs = [r for r in rpp if r["key"] != "TOTAL"]
        print(f"  {s:25s}  → {len(pairs)} пар  (zip: {zp_stem})")

    # ── АНАЛИЗ 1: пары с profit_total_pct > 10% в каждой стратегии
    threshold_profit = 10.0
    analysis1_rows = []
    for s_name in sorted(strategy_results):
        zp_stem, rpp = strategy_results[s_name]
        pairs = [r for r in rpp if r["key"] != "TOTAL"]
        high_profit = sorted(
            [p for p in pairs if p.get("profit_total_pct", 0) >= threshold_profit],
            key=lambda x: -x["profit_total_pct"]
        )
        if not high_profit:
            continue
        analysis1_rows.append((s_name, high_profit))

    # Сохраняем анализ 1 в markdown
    lines1 = [
        "# Анализ 1 — пары с profit > 10% в каждом бэктесте",
        "",
        f"Всего {len(strategy_results)} стратегий проанализировано.",
        f"Стратегий где хоть одна пара дала >= {threshold_profit}%: **{len(analysis1_rows)}**.",
        "",
    ]
    for s_name, hp in analysis1_rows:
        short_tag = s_name.replace("PPRFreqAI_", "")
        lines1.append(f"## {short_tag} ({len(hp)} прибыльных пар)")
        lines1.append("")
        lines1.append("| Pair | Profit % | Trades | WR % | PF | Calmar | MaxDD |")
        lines1.append("|---|---:|---:|---:|---:|---:|---:|")
        for p in hp:
            wr = p.get("winrate", 0) * 100
            lines1.append(
                f"| {p['key']} | {p['profit_total_pct']:.2f}% | {p['trades']} | "
                f"{wr:.1f}% | {p.get('profit_factor', 0):.2f} | "
                f"{p.get('calmar', 0):.2f} | {p.get('max_drawdown_account', 0)*100:.2f}% |"
            )
        lines1.append("")
    (out_dir / "analysis1_high_profit_per_strategy.md").write_text("\n".join(lines1))

    # ── АНАЛИЗ 2: устойчивость пар по всем стратегиям
    # pair -> list of dicts {strategy, profit_total_pct, profit_factor, trades, winrate}
    per_pair = defaultdict(list)
    for s_name, (zp_stem, rpp) in strategy_results.items():
        for p in rpp:
            if p["key"] == "TOTAL":
                continue
            per_pair[p["key"]].append({
                "strategy": s_name,
                "profit_pct": p.get("profit_total_pct", 0),
                "pf": p.get("profit_factor", 0) or 0,
                "trades": p.get("trades", 0),
                "wr": (p.get("winrate", 0) or 0) * 100,
            })

    rows = []
    n_strats = len(strategy_results)
    for pair, runs in per_pair.items():
        if not runs:
            continue
        profitable_count = sum(1 for r in runs if r["profit_pct"] > 0)
        pf_gt_14_count = sum(1 for r in runs if r["pf"] > 1.4)
        # Объединённое условие: было ли пара прибыльна И PF>1.4 хотя бы в одной → берём пересечение
        both_count = sum(1 for r in runs if r["profit_pct"] > 0 and r["pf"] > 1.4)

        # Финансовые средние (только по прибыльным проходам)
        prof_arr = [r["profit_pct"] for r in runs if r["profit_pct"] > 0]
        all_prof_arr = [r["profit_pct"] for r in runs]
        rows.append({
            "pair": pair,
            "n_runs": len(runs),
            "profitable": profitable_count,
            "profitable_pct": 100 * profitable_count / len(runs),
            "pf_gt_14": pf_gt_14_count,
            "pf_gt_14_pct": 100 * pf_gt_14_count / len(runs),
            "both": both_count,
            "both_pct": 100 * both_count / len(runs),
            "avg_profit_when_profitable": sum(prof_arr) / len(prof_arr) if prof_arr else 0,
            "avg_profit_overall": sum(all_prof_arr) / len(all_prof_arr),
            "avg_pf": sum(r["pf"] for r in runs) / len(runs),
            "median_pf": pd.Series([r["pf"] for r in runs]).median(),
            "best_profit_pct": max(r["profit_pct"] for r in runs),
            "worst_profit_pct": min(r["profit_pct"] for r in runs),
        })

    df = pd.DataFrame(rows)

    # Композитный rank: both_pct первичный, avg_profit вторичный
    df = df.sort_values(["both_pct", "avg_profit_overall"], ascending=[False, False]).reset_index(drop=True)

    top10 = df.head(10)

    lines2 = [
        "# Анализ 2 — Топ-10 самых устойчивых пар",
        "",
        f"Критерий устойчивости: **доля прогонов где profit > 0 AND profit_factor > 1.4** (колонка `both_pct`).",
        f"Дополнительный rank: средний profit_total_pct по всем прогонам.",
        f"Всего стратегий в анализе: **{n_strats}** (каждая пара тестировалась в этом числе).",
        "",
        "## Топ-10",
        "",
        "| # | Pair | both% (prof>0 AND PF>1.4) | profitable % | PF>1.4 % | avg profit % | best | worst | avg PF | median PF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, (_, r) in enumerate(top10.iterrows(), 1):
        lines2.append(
            f"| {i} | **{r['pair']}** | {r['both']}/{r['n_runs']} ({r['both_pct']:.0f}%) | "
            f"{r['profitable']}/{r['n_runs']} ({r['profitable_pct']:.0f}%) | "
            f"{r['pf_gt_14']}/{r['n_runs']} ({r['pf_gt_14_pct']:.0f}%) | "
            f"{r['avg_profit_overall']:+.2f}% | {r['best_profit_pct']:+.2f}% | {r['worst_profit_pct']:+.2f}% | "
            f"{r['avg_pf']:.2f} | {r['median_pf']:.2f} |"
        )

    # Также для контекста — низ топа (для сравнения)
    lines2 += [
        "",
        "## Аутсайдеры (последние 10 по устойчивости)",
        "",
        "| Pair | both% | avg profit | best | worst |",
        "|---|---:|---:|---:|---:|",
    ]
    bottom = df.tail(10).iloc[::-1]
    for _, r in bottom.iterrows():
        lines2.append(
            f"| {r['pair']} | {r['both_pct']:.0f}% | {r['avg_profit_overall']:+.2f}% | "
            f"{r['best_profit_pct']:+.2f}% | {r['worst_profit_pct']:+.2f}% |"
        )

    (out_dir / "analysis2_top10_stable_pairs.md").write_text("\n".join(lines2))
    df.to_csv(out_dir / "analysis2_per_pair_stats.csv", index=False)

    print()
    print(f"✅ Анализ 1: {out_dir / 'analysis1_high_profit_per_strategy.md'}")
    print(f"✅ Анализ 2: {out_dir / 'analysis2_top10_stable_pairs.md'}")
    print(f"✅ Per-pair CSV: {out_dir / 'analysis2_per_pair_stats.csv'}")
    print()
    print("=== ТОП-10 устойчивых пар ===")
    for i, (_, r) in enumerate(top10.iterrows(), 1):
        print(f"  {i:2d}. {r['pair']:25s}  both={r['both_pct']:5.1f}%  "
              f"profitable={r['profitable_pct']:5.1f}%  avg_PF={r['avg_pf']:.2f}  "
              f"avg_profit={r['avg_profit_overall']:+6.2f}%")


if __name__ == "__main__":
    main()
