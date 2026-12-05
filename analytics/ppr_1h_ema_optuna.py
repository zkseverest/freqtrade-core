"""
Optuna оптимизация параметров PPRFreqAI_1h_EMA
================================================
Использует кэшированные предсказания FreqAI — без повторного обучения.

Оптимизируемые параметры (логика входа/выхода, не индикаторы):
  min_return      : порог обоих EMA-таргетов [0.001 – 0.010]
  rr_ratio        : TP = entry ± risk × rr_ratio [1.0 – 3.0]
  max_trade_hours : форс-экзит по времени [10 – 40 свечей]

Цель: максимальный Total Profit % при ограничении Profit Factor > 1.5.

Алгоритм:
  1. Загружаем кэш предсказаний из models/ppr_1h_ema_31p_v1/backtesting_predictions/
  2. Загружаем 1h OHLCV для 31 пар, вычисляем PPR паттерн + SL/TP уровни
  3. Каждый трайл: симулируем сделки с новыми параметрами (< 1 сек на трайл)
  4. Возвращаем profit_pct (или штраф если PF < 1.5)

Запуск:
  python3 -u analytics/ppr_1h_ema_optuna.py

Dashboard (порт 8095):
  python3 analytics/run_optuna_dashboard.py  # поменяй DB на ppr_1h_ema_optuna.db
  https://freq.kos2ai.ru/optuna/

База: analytics/ppr_1h_ema_optuna.db
"""

import glob
import sys
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Ограничение памяти 6 ГБ ────────────────────────────────────────────────────
try:
    _6GB = 6 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (_6GB, _6GB))
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

MODEL_DIR   = Path("/home/dev/trade/user-data-ai/models/ppr_1h_ema_31p_v1")
DATA_DIR    = Path("/home/dev/trade/user-data-ai/data/binance/futures")
DB_PATH     = "sqlite:////home/dev/trade/analytics/ppr_1h_ema_optuna.db"
STUDY_NAME  = "ppr_1h_ema_31p"

SL_OFFSET   = 0.001   # отступ SL за пивот (0.1%)
N_TRIALS    = 2000    # количество трайлов Optuna
N_JOBS      = 1       # параллельных воркеров (1 = безопасно для SQLite)
MIN_TRADES  = 30      # минимум сделок, иначе трайл дисквалифицируется
STAKE       = 100.0   # USDT на сделку (для расчёта абсолютной прибыли)

PAIRS = [
    "BTC", "ETH", "BNB", "XRP", "DOGE", "DOT", "AAVE", "SOL", "ADA",
    "1000SHIB", "IOTA", "NEAR", "ZEC", "FIL", "TON", "SUI", "QTUM",
    "SUSHI", "HBAR", "1INCH", "AVAX", "EGLD", "BAND", "ATOM", "BCH",
    "XMR", "LINK", "TAO", "ARPA", "LTC", "OP",
]

# ══════════════════════════════════════════════════════════════════════════════
# 1. ЗАГРУЗКА КЭШИРОВАННЫХ ПРЕДСКАЗАНИЙ
# ══════════════════════════════════════════════════════════════════════════════

def load_predictions() -> dict[str, pd.DataFrame]:
    """
    Загружает все файлы кэша для каждой пары.
    Если бар встречается в нескольких окнах — берём последнее (более новая модель).
    Возвращает dict: pair → DataFrame с колонками date, ema20_8h, ema50_16h, do_predict.
    """
    pred_dir = MODEL_DIR / "backtesting_predictions"
    result   = {}

    for pair in PAIRS:
        key = pair.lower().replace("1000", "1000")
        files = sorted(pred_dir.glob(f"cb_{pair.lower()}_*_prediction.feather"))
        if not files:
            # Некоторые пары могут иметь другой формат имени (1000shib → 1000shib)
            files = sorted(pred_dir.glob(f"cb_{''.join(c for c in pair.lower())}_*_prediction.feather"))

        if not files:
            print(f"  ⚠️  Нет кэша для {pair}, пропускаем")
            continue

        frames = []
        for f in files:
            df = pd.read_feather(f)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)
        # Берём последнее предсказание для каждого бара (drop_duplicates сохраняет last)
        combined = combined.sort_values("date").drop_duplicates(subset="date", keep="last")
        combined = combined.rename(columns={
            "&-target_ema20_8h":  "ema20_8h",
            "&-target_ema50_16h": "ema50_16h",
        })[["date", "ema20_8h", "ema50_16h", "do_predict"]].reset_index(drop=True)

        result[pair] = combined

    print(f"Загружено предсказаний: {len(result)} пар")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 2. ЗАГРУЗКА OHLCV + PPR ПАТТЕРН
# ══════════════════════════════════════════════════════════════════════════════

def compute_ppr(df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет PPR паттерн и уровни SL/TP на историческом OHLCV."""
    c   = df["close"]
    h   = df["high"]
    lo  = df["low"]
    op  = df["open"]

    prev_close = c.shift(1)
    prev_open  = op.shift(1)
    prev_high  = h.shift(1)
    prev_low   = lo.shift(1)
    prev2_high = h.shift(2)
    prev2_low  = lo.shift(2)

    ppr_long = (
        (prev_close < prev_open)
        & (prev_low  < prev2_low)
        & (c  > op)
        & (c  > prev_high)
        & (lo >= prev_low)
    )

    ppr_short = (
        (prev_close > prev_open)
        & (prev_high > prev2_high)
        & (c  < op)
        & (c  < prev_low)
        & (h  <= prev_high)
    )

    df = df.copy()
    df["ppr_long"]  = ppr_long
    df["ppr_short"] = ppr_short
    df["prev_low"]  = prev_low
    df["prev_high"] = prev_high
    return df


def load_ohlcv_with_ppr(predictions: dict) -> dict[str, pd.DataFrame]:
    """
    Для каждой пары: загружает 1h OHLCV, вычисляет PPR,
    затем мержит с кэшированными предсказаниями.
    """
    result = {}

    for pair, pred_df in predictions.items():
        fname = DATA_DIR / f"{pair}_USDT_USDT-1h-futures.feather"
        if not fname.exists():
            print(f"  ⚠️  OHLCV не найден для {pair}")
            continue

        raw = pd.read_feather(fname)
        raw["date"] = pd.to_datetime(raw["date"], utc=True)
        raw = raw.sort_values("date").reset_index(drop=True)

        # Фильтруем только диапазон предсказаний
        dt_min = pred_df["date"].min()
        dt_max = pred_df["date"].max()
        # Берём чуть шире для корректного shift(1)/shift(2)
        raw = raw[raw["date"] >= dt_min - pd.Timedelta(hours=5)].copy()

        raw = compute_ppr(raw)

        # Мержим предсказания
        merged = pd.merge(raw, pred_df, on="date", how="inner")
        merged = merged.dropna(subset=["close", "ema20_8h", "ema50_16h"]).reset_index(drop=True)

        if len(merged) < 50:
            print(f"  ⚠️  Мало данных для {pair}: {len(merged)} баров")
            continue

        result[pair] = merged

    print(f"Подготовлено пар с данными: {len(result)}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 3. СИМУЛЯЦИЯ СДЕЛОК (быстрая, numpy-based)
# ══════════════════════════════════════════════════════════════════════════════

def simulate_pair(
    df: pd.DataFrame,
    min_return:      float,
    rr_ratio:        float,
    max_trade_hours: int,
    side:            str,   # "long" или "short"
) -> list[dict]:
    """
    Симулирует сделки для одной пары и одного направления.
    Запрет на открытие новой сделки пока предыдущая не закрыта.
    """
    closes     = df["close"].values
    highs      = df["high"].values
    lows       = df["low"].values
    prev_lows  = df["prev_low"].values
    prev_highs = df["prev_high"].values
    ema20      = df["ema20_8h"].values
    ema50      = df["ema50_16h"].values
    do_pred    = df["do_predict"].values
    ppr_sig    = df["ppr_long"].values if side == "long" else df["ppr_short"].values
    n          = len(df)

    trades   = []
    busy_until = -1  # индекс бара до которого пара "занята"

    for i in range(n - max_trade_hours - 1):
        # Пропускаем если пара занята открытой сделкой
        if i <= busy_until:
            continue

        # Условие входа
        if not ppr_sig[i]:
            continue
        if do_pred[i] != 1.0:
            continue

        if side == "long":
            if ema20[i] <= min_return or ema50[i] <= min_return:
                continue
            sl_price  = prev_lows[i]  * (1.0 - SL_OFFSET)
            entry     = closes[i]
            risk      = entry - sl_price
            if risk <= 0:
                continue
            tp_price  = entry + risk * rr_ratio

        else:  # short
            if ema20[i] >= -min_return or ema50[i] >= -min_return:
                continue
            sl_price  = prev_highs[i] * (1.0 + SL_OFFSET)
            entry     = closes[i]
            risk      = sl_price - entry
            if risk <= 0:
                continue
            tp_price  = entry - risk * rr_ratio

        # Лимитный ордер @ close(C2): проверяем таймаут 4h
        # (упрощение: считаем что ордер заполнен сразу на open следующей свечи)
        # Сканируем вперёд max_trade_hours баров
        outcome    = "time_exit"
        exit_bar   = i + max_trade_hours

        for j in range(i + 1, min(i + max_trade_hours + 1, n)):
            if side == "long":
                if lows[j] <= sl_price:
                    outcome  = "stop_loss"
                    exit_bar = j
                    break
                if highs[j] >= tp_price:
                    outcome  = "tp"
                    exit_bar = j
                    break
            else:
                if highs[j] >= sl_price:
                    outcome  = "stop_loss"
                    exit_bar = j
                    break
                if lows[j] <= tp_price:
                    outcome  = "tp"
                    exit_bar = j
                    break

        busy_until = exit_bar

        # Расчёт прибыли
        if outcome == "stop_loss":
            pnl_pct = -risk / entry  # ~-SL%
        elif outcome == "tp":
            pnl_pct = risk * rr_ratio / entry
        else:  # time_exit: берём цену закрытия последнего бара
            exit_price = closes[min(exit_bar, n - 1)]
            if side == "long":
                pnl_pct = (exit_price - entry) / entry
            else:
                pnl_pct = (entry - exit_price) / entry

        trades.append({
            "outcome": outcome,
            "pnl_pct": pnl_pct,
        })

    return trades


def run_simulation(
    data:            dict[str, pd.DataFrame],
    min_return:      float,
    rr_ratio:        float,
    max_trade_hours: int,
) -> dict:
    """Запускает симуляцию по всем парам и обоим направлениям."""
    all_trades = []

    for pair, df in data.items():
        for side in ("long", "short"):
            trades = simulate_pair(df, min_return, rr_ratio, max_trade_hours, side)
            all_trades.extend(trades)

    if not all_trades:
        return {"total_trades": 0, "profit_pct": 0.0, "pf": 0.0, "win_rate": 0.0}

    pnls   = np.array([t["pnl_pct"] for t in all_trades])
    gross_profit = float(pnls[pnls > 0].sum()) * STAKE
    gross_loss   = float(abs(pnls[pnls < 0].sum())) * STAKE

    return {
        "total_trades": len(all_trades),
        "profit_pct":   float(pnls.sum()) / max(len(data), 1) * 100,  # % per pair normalized
        "profit_total": float(pnls.sum()) * STAKE,
        "pf":           gross_profit / gross_loss if gross_loss > 0 else 99.0,
        "win_rate":     float((pnls > 0).mean()) * 100,
        "max_consec_loss": int(max(
            (sum(1 for _ in g) for k, g in
             __import__("itertools").groupby(pnls < 0) if k), default=0
        )),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. OBJECTIVE OPTUNA
# ══════════════════════════════════════════════════════════════════════════════

def make_objective(data: dict):
    def objective(trial: optuna.Trial) -> float:
        min_return      = trial.suggest_float("min_return",      0.001, 0.010, step=0.001)
        rr_ratio        = trial.suggest_float("rr_ratio",        1.0,   3.0,   step=0.1)
        max_trade_hours = trial.suggest_int  ("max_trade_hours", 10,    40)

        metrics = run_simulation(data, min_return, rr_ratio, max_trade_hours)

        # Логируем метрики как атрибуты трайла (видны в дашборде)
        trial.set_user_attr("total_trades", metrics["total_trades"])
        trial.set_user_attr("profit_total", round(metrics.get("profit_total", 0), 2))
        trial.set_user_attr("pf",           round(metrics["pf"],        2))
        trial.set_user_attr("win_rate",     round(metrics["win_rate"],  1))

        # Дисквалификация при малом числе сделок
        if metrics["total_trades"] < MIN_TRADES:
            return -99.0

        # Штраф за нарушение ограничения PF > 1.5
        if metrics["pf"] < 1.5:
            return -metrics["pf"]  # отрицательное значение = плохо

        return metrics["profit_pct"]

    return objective


# ══════════════════════════════════════════════════════════════════════════════
# 5. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def print_best(study: optuna.Study) -> None:
    best = study.best_trial
    print("\n" + "═" * 60)
    print(f"  Лучший трайл #{best.number}")
    print(f"  Profit score : {best.value:.4f}")
    print(f"  Параметры:")
    for k, v in best.params.items():
        print(f"    {k:20s} = {v}")
    print(f"  Метрики:")
    for k, v in best.user_attrs.items():
        print(f"    {k:20s} = {v}")
    print("═" * 60)


def main() -> None:
    print("═" * 60)
    print("  PPRFreqAI_1h_EMA — Optuna оптимизация")
    print("  Кэш: ppr_1h_ema_31p_v1")
    print("  Dashboard: https://freq.kos2ai.ru/optuna/")
    print("═" * 60)

    # ── Загрузка данных (один раз) ────────────────────────────────────────────
    print("\n[1/3] Загружаем кэшированные предсказания...")
    predictions = load_predictions()

    print("\n[2/3] Загружаем OHLCV и вычисляем PPR сигналы...")
    data = load_ohlcv_with_ppr(predictions)

    total_bars = sum(len(df) for df in data.values())
    print(f"      Итого баров: {total_bars:,} ({len(data)} пар)")

    # ── Проверочный прогон с дефолтными параметрами ───────────────────────────
    print("\n[3/3] Проверочный прогон (default params)...")
    check = run_simulation(data, min_return=0.005, rr_ratio=2.0, max_trade_hours=28)
    print(f"      Trades: {check['total_trades']}, "
          f"Profit%: {check['profit_pct']:.3f}, "
          f"PF: {check['pf']:.2f}, "
          f"WR: {check['win_rate']:.1f}%")

    # ── Optuna ────────────────────────────────────────────────────────────────
    print(f"\nЗапускаем Optuna: {N_TRIALS} трайлов → {DB_PATH}")
    print("Ctrl+C для остановки (результаты сохраняются в БД)\n")

    sampler = TPESampler(seed=42, n_startup_trials=50)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=DB_PATH,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    objective = make_objective(data)

    try:
        study.optimize(
            objective,
            n_trials=N_TRIALS,
            n_jobs=N_JOBS,
            show_progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")

    print_best(study)
    print(f"\nВсего трайлов в БД: {len(study.trials)}")
    print(f"Dashboard: https://freq.kos2ai.ru/optuna/")


if __name__ == "__main__":
    # Режим --best: только показать лучший результат
    if len(sys.argv) > 1 and sys.argv[1] == "--best":
        study = optuna.load_study(study_name=STUDY_NAME, storage=DB_PATH)
        print_best(study)
        sys.exit(0)

    main()
