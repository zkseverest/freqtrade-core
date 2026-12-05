#!/usr/bin/env python3
"""Экстрактор метрик из zip-результатов бэктеста freqtrade → компактный JSON.

Назначение: фабрика стратегий (agent/factory/) — директор и сабагент bt-analyst
принимают решения по гейтам на структурированных данных, а не по grep из логов.

Работает и локально, и на VPS-2 (только стандартная библиотека).

Использование:
    python3 collect_results.py <zip...> [--trades] [--per-pair] [--out FILE]

    <zip...>    один или несколько путей/глобов к backtest-result-*.zip
    --trades    добавить диагностику по сделкам (длительность, дни недели,
                топ-5 вклад, серии убыточных)
    --per-pair  добавить разбивку по парам
    --out FILE  записать JSON в файл (по умолчанию — stdout)
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from typing import Any


def _round(x: Any, nd: int = 2) -> Any:
    """Округление с защитой от None/нечисел."""
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


def _median(vals: list[float]) -> float | None:
    """Медиана списка (None для пустого)."""
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def trades_diagnostics(trades: list[dict]) -> dict:
    """Диагностика по списку сделок: длительность, дни недели, вклад топ-5, серии."""
    if not trades:
        return {}
    profits = [t.get("profit_abs", 0.0) or 0.0 for t in trades]
    durations = sorted(t.get("trade_duration", 0) or 0 for t in trades)  # минуты
    n = len(trades)

    # распределение входов по дням недели (0=Пн … 6=Вс) — ТОЛЬКО диагностика
    weekday_counter: Counter = Counter()
    weekday_pnl: dict[int, float] = {}
    for t in trades:
        od = t.get("open_date")
        if not od:
            continue
        try:
            wd = datetime.fromisoformat(str(od).replace("Z", "+00:00")).weekday()
        except ValueError:
            continue
        weekday_counter[wd] += 1
        weekday_pnl[wd] = weekday_pnl.get(wd, 0.0) + (t.get("profit_abs", 0.0) or 0.0)

    # максимальная серия убыточных подряд (по времени закрытия)
    by_close = sorted(trades, key=lambda t: t.get("close_timestamp") or t.get("close_date") or "")
    max_streak = streak = 0
    for t in by_close:
        if (t.get("profit_abs", 0.0) or 0.0) < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    total_profit = sum(profits)
    top5 = sorted(profits, reverse=True)[:5]
    exit_reasons = Counter(t.get("exit_reason", "?") for t in trades)

    # MFE/MAE (% от цены входа, по min_rate/max_rate) в разрезе exit_reason —
    # основание для решений о сдвиге барьеров (правила §5.B брифа фабрики)
    mfe_by_exit: dict[str, list[float]] = {}
    mae_by_exit: dict[str, list[float]] = {}
    for t in trades:
        o, lo, hi = t.get("open_rate"), t.get("min_rate"), t.get("max_rate")
        if not o or lo is None or hi is None:
            continue
        if t.get("is_short"):
            mfe, mae = 100.0 * (o - lo) / o, 100.0 * (hi - o) / o
        else:
            mfe, mae = 100.0 * (hi - o) / o, 100.0 * (o - lo) / o
        reason = t.get("exit_reason", "?")
        mfe_by_exit.setdefault(reason, []).append(mfe)
        mae_by_exit.setdefault(reason, []).append(mae)
    mfe_mae = {
        r: {"n": len(mfe_by_exit[r]),
            "mfe_med_pct": _round(_median(mfe_by_exit[r])),
            "mae_med_pct": _round(_median(mae_by_exit.get(r, [])))}
        for r in sorted(mfe_by_exit)
    }

    return {
        "duration_min_median_h": _round(durations[n // 2] / 60, 1),
        "duration_p25_p75_h": [_round(durations[n // 4] / 60, 1), _round(durations[(3 * n) // 4] / 60, 1)],
        "weekday_n": {str(k): weekday_counter[k] for k in sorted(weekday_counter)},
        "weekday_pnl": {str(k): _round(v) for k, v in sorted(weekday_pnl.items())},
        "top5_profit_abs": _round(sum(top5)),
        "top5_share_of_total": _round(sum(top5) / total_profit, 3) if total_profit > 0 else None,
        "max_losing_streak": max_streak,
        "exit_reasons": dict(exit_reasons.most_common()),
        "mfe_mae_by_exit": mfe_mae,
    }


def extract_one(zip_path: str, with_trades: bool, per_pair: bool) -> dict:
    """Извлечь метрики одного zip-результата (все стратегии внутри)."""
    out: dict = {"file": zip_path}
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = [n for n in z.namelist()
                     if n.endswith(".json") and "meta" not in n and "config" not in n]
            if not names:
                out["error"] = "нет основного JSON в архиве"
                return out
            data = json.loads(z.read(names[0]))
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError, KeyError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out

    strategies = data.get("strategy", {})
    out["strategies"] = []
    for strat_name, s in strategies.items():
        trades = s.get("trades", [])
        wins = s.get("wins")
        losses = s.get("losses")
        draws = s.get("draws")
        total = s.get("total_trades", len(trades))
        if wins is None and trades:  # fallback: считаем из сделок
            wins = sum(1 for t in trades if (t.get("profit_abs", 0) or 0) > 0)
            losses = sum(1 for t in trades if (t.get("profit_abs", 0) or 0) < 0)
            draws = total - wins - losses
        wr = _round(100.0 * wins / total, 1) if total and wins is not None else None

        rec: dict = {
            "strategy": strat_name,
            "timerange": f"{s.get('backtest_start', '?')} → {s.get('backtest_end', '?')}",
            "n_trades": total,
            "profit_total_abs": _round(s.get("profit_total_abs")),
            "profit_total_pct": _round(100.0 * s.get("profit_total", 0.0), 2),
            "profit_factor": _round(s.get("profit_factor"), 3),
            "winrate_pct": wr,
            "wins_draws_losses": [wins, draws, losses],
            "max_drawdown_abs": _round(s.get("max_drawdown_abs")),
            "max_drawdown_account_pct": _round(100.0 * s.get("max_drawdown_account", 0.0), 2),
            "trades_per_day": _round(s.get("trades_per_day"), 3),
            "long_short_n": [s.get("trade_count_long"), s.get("trade_count_short")],
        }
        if per_pair:
            rec["per_pair"] = [
                {"pair": p.get("key"), "n": p.get("trades"),
                 "profit_abs": _round(p.get("profit_total_abs")),
                 "wr_pct": _round(100.0 * p.get("wins", 0) / p["trades"], 1) if p.get("trades") else None}
                for p in s.get("results_per_pair", []) if p.get("key") != "TOTAL"
            ]
        if with_trades:
            rec["diagnostics"] = trades_diagnostics(trades)
        out["strategies"].append(rec)
    return out


def main() -> None:
    """Точка входа CLI."""
    ap = argparse.ArgumentParser(description="freqtrade backtest zip → компактный JSON метрик")
    ap.add_argument("zips", nargs="+", help="пути/глобы к backtest-result-*.zip")
    ap.add_argument("--trades", action="store_true", help="диагностика по сделкам")
    ap.add_argument("--per-pair", action="store_true", help="разбивка по парам")
    ap.add_argument("--out", default=None, help="файл вывода (по умолчанию stdout)")
    args = ap.parse_args()

    paths: list[str] = []
    for pattern in args.zips:
        matched = sorted(glob.glob(pattern))
        paths.extend(matched if matched else [pattern])

    results = [extract_one(p, args.trades, args.per_pair) for p in paths]
    text = json.dumps(results, ensure_ascii=False, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"OK: {len(results)} файлов → {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
