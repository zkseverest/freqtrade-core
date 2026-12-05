"""
Optuna оптимизация PPRFreqAI_1h_EMA — кэш 2025 года
====================================================
Модель: ppr_1h_ema_31p_2025 (31 пара, Jan–Dec 2025)
Study: ppr_1h_ema_31p_2025 → та же БД → виден в дашборде

Пространство поиска:
  min_return      : 0.001 – 0.010, шаг 0.002
  rr_ratio        : 1.0  – 3.0,   шаг 0.1
  max_trade_hours : 10   – 40,    шаг 2

Запуск:
  python3 -u analytics/ppr_1h_ema_2025_optuna.py
  python3    analytics/ppr_1h_ema_2025_optuna.py --best

Dashboard: http://77.73.232.19:8095/dashboard
"""

import sys
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

try:
    resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3,) * 2)
except Exception:
    pass

# ══════════════════════════════════════════════════════════════════════════════
MODEL_DIR  = Path("/home/dev/trade/user-data-ai/models/ppr_1h_ema_31p_2025")
DATA_DIR   = Path("/home/dev/trade/user-data-ai/data/binance/futures")
DB_PATH    = "sqlite:////home/dev/trade/analytics/ppr_1h_ema_optuna.db"
STUDY_NAME = "ppr_1h_ema_31p_2025"

SL_OFFSET  = 0.001
N_TRIALS   = 2000
N_JOBS     = 1
MIN_TRADES = 50
STAKE      = 100.0

PAIRS = [
    "BTC", "ETH", "BNB", "XRP", "DOGE", "DOT", "AAVE", "SOL", "ADA",
    "1000SHIB", "IOTA", "NEAR", "ZEC", "FIL", "TON", "SUI", "QTUM",
    "SUSHI", "HBAR", "1INCH", "AVAX", "EGLD", "BAND", "ATOM", "BCH",
    "XMR", "LINK", "TAO", "ARPA", "LTC", "OP",
]
# ══════════════════════════════════════════════════════════════════════════════


def load_predictions() -> dict:
    pred_dir = MODEL_DIR / "backtesting_predictions"
    result = {}
    for pair in PAIRS:
        files = sorted(pred_dir.glob(f"cb_{pair.lower()}_*_prediction.feather"))
        if not files:
            continue
        frames = []
        for f in files:
            df = pd.read_feather(f)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            frames.append(df)
        combined = (pd.concat(frames, ignore_index=True)
                    .sort_values("date")
                    .drop_duplicates(subset="date", keep="last")
                    .rename(columns={"&-target_ema20_8h": "ema20_8h",
                                     "&-target_ema50_16h": "ema50_16h"})
                    [["date", "ema20_8h", "ema50_16h", "do_predict"]]
                    .reset_index(drop=True))
        result[pair] = combined
    print(f"Предсказания: {len(result)} пар, "
          f"~{sum(len(v) for v in result.values()):,} баров")
    return result


def compute_ppr(df: pd.DataFrame) -> pd.DataFrame:
    c, h, lo, op = df["close"], df["high"], df["low"], df["open"]
    pc, po = c.shift(1), op.shift(1)
    ph, pl = h.shift(1), lo.shift(1)
    p2h, p2l = h.shift(2), lo.shift(2)
    df = df.copy()
    df["ppr_long"]  = (pc < po) & (pl < p2l) & (c > op) & (c > ph) & (lo >= pl)
    df["ppr_short"] = (pc > po) & (ph > p2h) & (c < op) & (c < pl) & (h <= ph)
    df["prev_low"]  = pl
    df["prev_high"] = ph
    return df


def load_ohlcv(predictions: dict) -> dict:
    result = {}
    for pair, pred in predictions.items():
        f = DATA_DIR / f"{pair}_USDT_USDT-1h-futures.feather"
        if not f.exists():
            continue
        raw = (pd.read_feather(f)
               .assign(date=lambda d: pd.to_datetime(d["date"], utc=True))
               .sort_values("date"))
        raw = raw[raw["date"] >= pred["date"].min() - pd.Timedelta(hours=5)]
        raw = compute_ppr(raw)
        merged = (pd.merge(raw, pred, on="date", how="inner")
                  .dropna(subset=["close", "ema20_8h", "ema50_16h"])
                  .reset_index(drop=True))
        if len(merged) >= 50:
            result[pair] = merged
    print(f"OHLCV+PPR готово: {len(result)} пар")
    return result


def simulate_pair(df, min_return, rr_ratio, max_trade_hours, side):
    closes, highs, lows = df["close"].values, df["high"].values, df["low"].values
    prev_lows, prev_highs = df["prev_low"].values, df["prev_high"].values
    ema20, ema50 = df["ema20_8h"].values, df["ema50_16h"].values
    do_pred = df["do_predict"].values
    ppr_sig = df["ppr_long"].values if side == "long" else df["ppr_short"].values
    n = len(df)
    trades, busy = [], -1

    for i in range(n - max_trade_hours - 1):
        if i <= busy or not ppr_sig[i] or do_pred[i] != 1.0:
            continue
        if side == "long":
            if ema20[i] <= min_return or ema50[i] <= min_return:
                continue
            sl = prev_lows[i] * (1.0 - SL_OFFSET)
            risk = closes[i] - sl
        else:
            if ema20[i] >= -min_return or ema50[i] >= -min_return:
                continue
            sl = prev_highs[i] * (1.0 + SL_OFFSET)
            risk = sl - closes[i]
        if risk <= 0:
            continue

        tp = closes[i] + risk * rr_ratio if side == "long" else closes[i] - risk * rr_ratio
        outcome, exit_bar = "time_exit", i + max_trade_hours

        for j in range(i + 1, min(i + max_trade_hours + 1, n)):
            if side == "long":
                if lows[j] <= sl:  outcome, exit_bar = "stop_loss", j; break
                if highs[j] >= tp: outcome, exit_bar = "tp", j; break
            else:
                if highs[j] >= sl: outcome, exit_bar = "stop_loss", j; break
                if lows[j] <= tp:  outcome, exit_bar = "tp", j; break

        busy = exit_bar
        if outcome == "stop_loss":
            pnl = -risk / closes[i]
        elif outcome == "tp":
            pnl = risk * rr_ratio / closes[i]
        else:
            ep = closes[min(exit_bar, n - 1)]
            pnl = (ep - closes[i]) / closes[i] if side == "long" else (closes[i] - ep) / closes[i]
        trades.append(pnl)
    return trades


def run_simulation(data, min_return, rr_ratio, max_trade_hours):
    all_pnl = []
    for df in data.values():
        for side in ("long", "short"):
            all_pnl.extend(simulate_pair(df, min_return, rr_ratio, max_trade_hours, side))
    if not all_pnl:
        return {"total_trades": 0, "profit_pct": 0.0, "pf": 0.0, "win_rate": 0.0}
    pnls = np.array(all_pnl)
    gp = float(pnls[pnls > 0].sum()) * STAKE
    gl = float(abs(pnls[pnls < 0].sum())) * STAKE
    return {
        "total_trades": len(pnls),
        "profit_pct":   float(pnls.sum()) / max(len(data), 1) * 100,
        "profit_total": float(pnls.sum()) * STAKE,
        "pf":           gp / gl if gl > 0 else 99.0,
        "win_rate":     float((pnls > 0).mean()) * 100,
    }


def make_objective(data):
    def objective(trial):
        min_return      = trial.suggest_float("min_return",      0.001, 0.010, step=0.002)
        rr_ratio        = trial.suggest_float("rr_ratio",        1.0,   3.0,   step=0.1)
        max_trade_hours = trial.suggest_int  ("max_trade_hours", 10,    40,    step=2)

        m = run_simulation(data, min_return, rr_ratio, max_trade_hours)

        trial.set_user_attr("total_trades", m["total_trades"])
        trial.set_user_attr("profit_total", round(m.get("profit_total", 0), 2))
        trial.set_user_attr("pf",           round(m["pf"], 2))
        trial.set_user_attr("win_rate",     round(m["win_rate"], 1))

        if m["total_trades"] < MIN_TRADES:
            return -99.0
        if m["pf"] < 1.5:
            return -m["pf"]
        return m["profit_pct"]
    return objective


def print_best(study):
    b = study.best_trial
    print("\n" + "═" * 58)
    print(f"  Лучший трайл #{b.number}  |  Score: {b.value:.4f}")
    print(f"  Параметры:")
    for k, v in b.params.items():
        print(f"    {k:20s} = {v}")
    print(f"  Метрики:")
    for k, v in b.user_attrs.items():
        print(f"    {k:20s} = {v}")
    print("═" * 58)


def main():
    print("═" * 58)
    print("  PPRFreqAI_1h_EMA — Optuna 2025 год")
    print(f"  Study: {STUDY_NAME}")
    print(f"  DB:    {DB_PATH}")
    print(f"  Dashboard: http://77.73.232.19:8095/dashboard")
    print("═" * 58)

    print("\n[1/3] Загружаем кэш предсказаний...")
    predictions = load_predictions()

    print("\n[2/3] Загружаем OHLCV + PPR сигналы...")
    data = load_ohlcv(predictions)
    print(f"      Итого баров: {sum(len(d) for d in data.values()):,}")

    print("\n[3/3] Проверочный прогон (дефолт: mr=0.001, rr=2.0, th=28)...")
    check = run_simulation(data, 0.001, 2.0, 28)
    print(f"      Trades: {check['total_trades']}, "
          f"Profit%: {check['profit_pct']:.3f}, "
          f"PF: {check['pf']:.2f}, "
          f"WR: {check['win_rate']:.1f}%")

    print(f"\nOptuna: {N_TRIALS} трайлов → {DB_PATH}")
    print("Ctrl+C сохраняет прогресс в БД\n")

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=DB_PATH,
        direction="maximize",
        sampler=TPESampler(seed=42, n_startup_trials=50),
        load_if_exists=True,
    )

    try:
        study.optimize(make_objective(data), n_trials=N_TRIALS,
                       n_jobs=N_JOBS, show_progress_bar=True)
    except KeyboardInterrupt:
        print("\nОстановлено.")

    print_best(study)
    print(f"\nВсего трайлов в БД: {len(study.trials)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--best":
        study = optuna.load_study(study_name=STUDY_NAME, storage=DB_PATH)
        print_best(study)
        sys.exit(0)
    main()
