"""
Oracle для extrema-таргета: торгует разворот от экстремума.

Логика трейда:
  - target[t] < -threshold → LONG в close[t]
      TP = close[t] + atr_mult * ATR14[t]
  - target[t] > +threshold → SHORT в close[t]
      TP = close[t] - atr_mult * ATR14[t]
  - Выход: первым наступает TP (high >= TP для лонга, low <= TP для шорта)
    или time_stop_h баров прошло → выход в close[t + time_stop_h].
  - Нет принудительного SL — oracle видит будущее и ставит только "правильные" TP.

PnL на сигнальном баре t: direction * (exit_price - entry_price) / entry_price - fee
Несигнальные бары: pnl = 0.0 (включаются в Sharpe знаменатель).
Последние time_stop_h баров: pnl = NaN (исключаются из расчётов).

Возвращает тот же интерфейс что oracle_regression:
  {"sharpe", "winrate", "tp_hit_rate", "n_trades", "total_return", "pnl"}
"""
import numpy as np
import pandas as pd
import pandas_ta as ta


def oracle_extrema_atr(
    df: pd.DataFrame,
    target: pd.Series,
    atr_mult: float = 2.0,
    time_stop_h: int = 24,
    threshold: float = 0.3,
    fee: float = 0.0005,
    periods_per_year: int = 24 * 365,
    atr_period: int = 14,
) -> dict:
    empty = {
        "sharpe": np.nan, "winrate": np.nan, "tp_hit_rate": np.nan,
        "n_trades": 0, "total_return": 0.0, "signals_per_year": 0,
        "pnl": pd.Series(dtype=float),
    }

    target = target.reindex(df.index)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)

    closes = df["close"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    atr_vals = atr.values.astype(float)
    target_vals = target.values.astype(float)
    n = len(df)

    pnl_arr = np.full(n, np.nan)
    tp_hits = []

    for i in range(n):
        t_val = target_vals[i]

        # баары в конце где нельзя завершить сделку — оставляем nan
        if i + time_stop_h >= n:
            continue
        # nan target или atr — пропускаем, оставляем nan
        if np.isnan(t_val) or np.isnan(atr_vals[i]):
            continue

        if t_val < -threshold:
            direction = 1
            tp_price = closes[i] + atr_mult * atr_vals[i]
        elif t_val > threshold:
            direction = -1
            tp_price = closes[i] - atr_mult * atr_vals[i]
        else:
            pnl_arr[i] = 0.0  # несигнальный бар — ноль в PnL
            continue

        # симуляция сделки вперёд
        exit_price = closes[i + time_stop_h]
        tp_hit = False
        for j in range(i + 1, i + time_stop_h + 1):
            if direction == 1 and highs[j] >= tp_price:
                exit_price = tp_price
                tp_hit = True
                break
            elif direction == -1 and lows[j] <= tp_price:
                exit_price = tp_price
                tp_hit = True
                break

        trade_pnl = direction * (exit_price - closes[i]) / closes[i] - fee
        pnl_arr[i] = trade_pnl
        tp_hits.append(tp_hit)

    pnl_series = pd.Series(pnl_arr, index=df.index)
    pnl_clean = pnl_series.dropna()

    signal_mask = pnl_clean != 0.0
    trades_pnl = pnl_clean[signal_mask]
    n_trades = len(trades_pnl)

    if n_trades == 0:
        return {**empty, "pnl": pnl_clean}

    std_all = pnl_clean.std()
    sharpe = (
        pnl_clean.mean() / std_all * np.sqrt(periods_per_year)
        if std_all > 0 else 0.0
    )
    winrate = float((trades_pnl > 0).mean())
    tp_hit_rate = float(np.mean(tp_hits)) if tp_hits else np.nan
    signals_per_year = int(round(n_trades / (len(df) / periods_per_year)))

    return {
        "sharpe": float(sharpe),
        "winrate": winrate,
        "tp_hit_rate": tp_hit_rate,
        "n_trades": n_trades,
        "signals_per_year": signals_per_year,
        "total_return": float(trades_pnl.sum()),
        "pnl": pnl_clean,
    }
