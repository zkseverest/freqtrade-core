import numpy as np
import pandas as pd

def oracle_regression(
    df: pd.DataFrame,
    target: pd.Series,
    horizon: int,
    fee: float = 0.0005,
    threshold_std: float = 0.5,
    periods_per_year: int = 24 * 365,
) -> dict:
    """
    Oracle backtest for regression target with fixed horizon.
    Signal: +1 if target > threshold_std * std(target),
            -1 if target < -threshold_std * std(target),
             0 otherwise.
    PnL = signal * future_return - fee * abs(signal)
    where future_return = close.pct_change(horizon).shift(-horizon)
    """
    # Ensure target is aligned with df index
    target = target.reindex(df.index)
    std_target = target.std()
    if std_target == 0 or np.isnan(std_target):
        return {"sharpe": np.nan, "winrate": np.nan, "n_trades": 0, "total_return": 0.0, "pnl": pd.Series(dtype=float)}
    threshold = std_target * threshold_std
    signal = pd.Series(np.where(target > threshold, 1, np.where(target < -threshold, -1, 0)), index=df.index)
    future_ret = df["close"].pct_change(horizon).shift(-horizon)
    pnl = signal * future_ret - fee * signal.abs()
    pnl_series = pd.Series(pnl, index=df.index)
    pnl_clean = pnl_series.dropna()
    if pnl_clean.empty or pnl_clean.std() == 0:
        return {"sharpe": np.nan, "winrate": np.nan, "n_trades": 0, "total_return": 0.0, "pnl": pnl_clean}
    # trades where signal != 0
    trades_mask = signal != 0
    trades_pnl = pnl_clean[trades_mask.reindex(pnl_clean.index, fill_value=False)]
    sharpe = pnl_clean.mean() / pnl_clean.std() * np.sqrt(periods_per_year)
    winrate = (trades_pnl > 0).mean() if len(trades_pnl) > 0 else np.nan
    return {
        "sharpe": float(sharpe),
        "winrate": float(winrate) if not np.isnan(winrate) else np.nan,
        "n_trades": int((signal != 0).sum()),
        "total_return": float(pnl_clean.sum()),
        "pnl": pnl_clean,
    }