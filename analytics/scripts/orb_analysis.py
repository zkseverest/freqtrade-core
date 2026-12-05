#!/usr/bin/env python3
"""
ORB (Opening Range Breakout) — статистический анализ
=====================================================
Стратегия: пробой диапазона первых N минут NY-сессии (9:30 AM ET).

Алгоритм для каждого торгового дня:
1. Берём первые RANGE_MINUTES свечей после открытия NY (9:30 AM ET)
2. Считаем Range High / Range Low
3. Ищем первый пробой в любую сторону
4. Фиксируем исход: TP (2R достигнут) или SL (стоп за другую границу)

Статистика:
- Win rate, Expected Value, p-value (биномиальный тест vs 50%)
- Разбивка: по паре, по дню недели, по месяцу, по направлению
"""

import os
import sys
import json
import warnings
from datetime import time as dtime

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Параметры стратегии
# ─────────────────────────────────────────────
DATA_PATH       = "/freqtrade/user_data/data/binance/futures"
OUTPUT_CSV      = "/freqtrade/user_data/data/orb_results.csv"
OUTPUT_JSON     = "/freqtrade/user_data/data/orb_summary.json"

RANGE_MINUTES   = 5       # длина opening range (свечей 1m)
REWARD_RATIO    = 2.0     # TP / SL (R:R)
LOOKBACK_MINS   = 180     # окно поиска исхода (минут после пробоя)
MIN_RANGE_PCT   = 0.01    # минимальный размер range (% от цены), фильтр дней с 0-волатильностью

NY_OPEN_H       = 9       # NY open time
NY_OPEN_M       = 30      # 9:30 AM ET

PAIRS = [
    "ADA_USDT_USDT",
    "AVAX_USDT_USDT",
    "BNB_USDT_USDT",
    "BTC_USDT_USDT",
    "DOGE_USDT_USDT",
    "DOT_USDT_USDT",
    "ETH_USDT_USDT",
    "LINK_USDT_USDT",
    "SOL_USDT_USDT",
    "XRP_USDT_USDT",
]

# ─────────────────────────────────────────────
# Анализ одной пары
# ─────────────────────────────────────────────

def analyze_pair(filepath: str, pair_label: str) -> list[dict]:
    """
    Загружаем 1m данные и анализируем каждый торговый день.
    Возвращаем список dict с результатами каждого дня.
    """
    df = pd.read_feather(filepath)

    # Убеждаемся что дата timezone-aware (UTC)
    if df["date"].dt.tz is None:
        df["date"] = df["date"].dt.tz_localize("UTC")

    # Конвертируем в Eastern Time (автоматически учитывает DST)
    df["date_et"] = df["date"].dt.tz_convert("America/New_York")
    df["date_only_et"] = df["date_et"].dt.date
    df["hour_et"]   = df["date_et"].dt.hour
    df["minute_et"] = df["date_et"].dt.minute

    results = []

    for date, day_df in df.groupby("date_only_et"):
        day_df = day_df.sort_values("date").reset_index(drop=True)

        # ── Открытие NY: ровно 9:30 AM ET ──
        range_mask = (
            (day_df["hour_et"] == NY_OPEN_H) &
            (day_df["minute_et"] >= NY_OPEN_M) &
            (day_df["minute_et"] < NY_OPEN_M + RANGE_MINUTES)
        )
        range_candles = day_df[range_mask]

        if len(range_candles) < RANGE_MINUTES:
            continue  # не хватает свечей (пропуск, выходной)

        range_high = range_candles["high"].max()
        range_low  = range_candles["low"].min()
        range_size = range_high - range_low
        range_pct  = range_size / range_low * 100

        if range_pct < MIN_RANGE_PCT:
            continue  # нулевая волатильность — пропускаем

        # ── Свечи после range ──
        after_start_m = NY_OPEN_M + RANGE_MINUTES   # 9:35
        after_end_m   = NY_OPEN_M + RANGE_MINUTES + LOOKBACK_MINS  # 9:35 + 180

        after_h_start = NY_OPEN_H + after_start_m // 60
        after_m_start = after_start_m % 60
        after_h_end   = NY_OPEN_H + after_end_m // 60
        after_m_end   = after_end_m % 60

        after_mask = (
            (
                (day_df["hour_et"] > after_h_start) |
                ((day_df["hour_et"] == after_h_start) & (day_df["minute_et"] >= after_m_start))
            ) & (
                (day_df["hour_et"] < after_h_end) |
                ((day_df["hour_et"] == after_h_end) & (day_df["minute_et"] < after_m_end))
            )
        )
        post_df = day_df[after_mask].reset_index(drop=True)

        if len(post_df) < 5:
            continue

        # ── Ищем первый пробой ──
        breakout_dir   = None
        breakout_idx   = None

        for i, row in post_df.iterrows():
            if row["close"] > range_high:
                breakout_dir = "LONG"
                breakout_idx = i
                break
            elif row["close"] < range_low:
                breakout_dir = "SHORT"
                breakout_idx = i
                break

        if breakout_dir is None:
            results.append({
                "date": str(date), "pair": pair_label,
                "result": "NO_BREAKOUT", "direction": None, "won": None,
                "range_pct": round(range_pct, 4),
            })
            continue

        # ── Цены входа / цели / стопа ──
        if breakout_dir == "LONG":
            entry  = range_high
            target = entry + REWARD_RATIO * range_size
            stop   = range_low
        else:
            entry  = range_low
            target = entry - REWARD_RATIO * range_size
            stop   = range_high

        # ── Ищем исход (TP или SL) в свечах после пробоя ──
        post_breakout = post_df.iloc[breakout_idx + 1:].reset_index(drop=True)
        result = "TIMEOUT"
        won    = None

        for _, row in post_breakout.iterrows():
            if breakout_dir == "LONG":
                if row["high"] >= target:
                    result, won = "TP", True
                    break
                if row["low"] <= stop:
                    result, won = "SL", False
                    break
            else:  # SHORT
                if row["low"] <= target:
                    result, won = "TP", True
                    break
                if row["high"] >= stop:
                    result, won = "SL", False
                    break

        results.append({
            "date": str(date), "pair": pair_label,
            "result": result, "direction": breakout_dir,
            "won": won, "range_pct": round(range_pct, 4),
        })

    return results


# ─────────────────────────────────────────────
# Вывод статистики
# ─────────────────────────────────────────────

def print_stats(df: pd.DataFrame, label: str) -> dict:
    """Рассчитывает и выводит статистику. Возвращает dict с итогами."""
    total_days = len(df)
    no_break   = (df["result"] == "NO_BREAKOUT").sum()
    timeout    = (df["result"] == "TIMEOUT").sum()
    trades_df  = df[df["result"].isin(["TP", "SL"])]
    total_t    = len(trades_df)

    if total_t == 0:
        print(f"\n  [{label}] нет завершённых сделок")
        return {}

    wins     = int(trades_df["won"].sum())
    wr       = wins / total_t
    ev       = wr * REWARD_RATIO - (1 - wr) * 1.0

    # Биномиальный тест: значимо ли win rate > 33.3% (точка безубытка при R:R=2)?
    breakeven_wr = 1.0 / (1.0 + REWARD_RATIO)   # = 0.333 при R:R=2
    binom    = stats.binomtest(wins, total_t, p=breakeven_wr, alternative="greater")
    p_val    = binom.pvalue
    sig      = "✓ ЗНАЧИМО" if p_val < 0.05 else "✗ не значимо"

    print(f"\n{'═'*58}")
    print(f"  {label}")
    print(f"{'═'*58}")
    print(f"  Всего дней:            {total_days}")
    print(f"  Нет пробоя:            {no_break}  ({no_break/total_days*100:.1f}%)")
    print(f"  Таймаут:               {timeout}")
    print(f"  Завершённых сделок:    {total_t}")
    print(f"  ─────────────────────────────────────────")
    print(f"  Win rate:              {wr*100:.1f}%  ({wins}/{total_t})")
    print(f"  Expected Value:        {ev:+.3f}R  {'⬆' if ev > 0 else '⬇'}")
    print(f"  p-value (H₀: WR={breakeven_wr*100:.1f}% безубыток): {p_val:.4f}  {sig}")

    for direction in ["LONG", "SHORT"]:
        d  = trades_df[trades_df["direction"] == direction]
        if len(d) > 0:
            dwr = d["won"].sum() / len(d)
            print(f"  {direction:<6}: {dwr*100:.1f}% WR  ({int(d['won'].sum())}/{len(d)})")

    return {
        "label": label, "days": total_days, "no_breakout": int(no_break),
        "timeout": int(timeout), "trades": total_t, "wins": wins,
        "win_rate": round(wr, 4), "ev": round(ev, 4), "p_value": round(p_val, 4),
        "significant": bool(p_val < 0.05),
    }


# ─────────────────────────────────────────────
# Точка входа
# ─────────────────────────────────────────────

def main():
    print(f"\n{'═'*58}")
    print(f"  ORB ANALYSIS — NY Session (9:30 AM ET)")
    print(f"  Range: {RANGE_MINUTES} мин  |  TP: {REWARD_RATIO}R  |  Окно: {LOOKBACK_MINS} мин")
    print(f"{'═'*58}")

    all_results = []
    summary     = []

    for pair_name in PAIRS:
        filepath = f"{DATA_PATH}/{pair_name}-1m-futures.feather"
        if not os.path.exists(filepath):
            print(f"  [SKIP] не найден файл: {pair_name}")
            continue

        label = pair_name.replace("_USDT_USDT", "/USDT")
        print(f"\n  Обрабатываю {label}...", end="", flush=True)
        results = analyze_pair(filepath, label)
        all_results.extend(results)
        print(f" {len(results)} дней")

        pair_df = pd.DataFrame(results)
        s = print_stats(pair_df, label)
        if s:
            summary.append(s)

    # ── Сводная статистика по всем парам ──
    all_df = pd.DataFrame(all_results)
    all_df["date"] = pd.to_datetime(all_df["date"])

    s = print_stats(all_df, "ВСЕ ПАРЫ ВМЕСТЕ")
    if s:
        summary.append(s)

    # ── Разбивка по дню недели ──
    trades_df = all_df[all_df["result"].isin(["TP", "SL"])].copy()
    trades_df["weekday"] = trades_df["date"].dt.day_name()

    print("\n\n📅 Win rate по дням недели (все пары):")
    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for day in weekdays:
        d = trades_df[trades_df["weekday"] == day]
        if len(d) > 0:
            wr = d["won"].sum() / len(d)
            bar = "█" * int(wr * 20)
            print(f"  {day:<11}: {bar:<20} {wr*100:.1f}% ({int(d['won'].sum())}/{len(d)})")

    # ── Разбивка по месяцу ──
    trades_df["month"] = trades_df["date"].dt.to_period("M")
    print("\n📅 Win rate по месяцам (все пары):")
    for month in sorted(trades_df["month"].unique()):
        d = trades_df[trades_df["month"] == month]
        wr = d["won"].sum() / len(d)
        bar = "█" * int(wr * 20)
        print(f"  {str(month)}: {bar:<20} {wr*100:.1f}% ({int(d['won'].sum())}/{len(d)})")

    # ── Разбивка по размеру range ──
    print("\n📊 Win rate по размеру range (квантили):")
    trades_df["range_q"] = pd.qcut(trades_df["range_pct"], q=4,
                                    labels=["Q1 (маленький)", "Q2", "Q3", "Q4 (большой)"])
    for q in ["Q1 (маленький)", "Q2", "Q3", "Q4 (большой)"]:
        d = trades_df[trades_df["range_q"] == q]
        if len(d) > 0:
            wr = d["won"].sum() / len(d)
            print(f"  {q:<18}: {wr*100:.1f}% ({int(d['won'].sum())}/{len(d)})")

    # ── Сохранение ──
    all_df.to_csv(OUTPUT_CSV, index=False)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n\n✅ Детальные результаты → {OUTPUT_CSV}")
    print(f"✅ Сводка              → {OUTPUT_JSON}\n")


if __name__ == "__main__":
    main()
