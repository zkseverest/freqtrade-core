import pandas as pd
import numpy as np

def fixed_horizon_capture(df: pd.DataFrame, target: pd.Series, horizon: int) -> dict:
    """
    Calculate what portion of the maximum possible movement is captured
    by exiting after exactly `horizon` periods.
    For long signal: max profit = (future_high - close) / close
                     max loss  = (close - future_low) / close
    For short signal: max profit = (close - future_low) / close
                     max loss  = (future_high - close) / close
    Capture = |target| / max_possible_movement_in_direction_of_signal
    """
    # Align target with df index
    target = target.reindex(df.index)
    
    # Future high/low over the horizon
    fwd_high = df["high"].rolling(horizon).max().shift(-horizon)
    fwd_low = df["low"].rolling(horizon).min().shift(-horizon)
    
    # Maximum possible profit for long and short
    max_long = (fwd_high - df["close"]) / df["close"]
    max_short = (df["close"] - fwd_low) / df["close"]
    
    # Actual potential (absolute value of target)
    actual = np.abs(target)
    
    # Determine direction based on target sign (positive = long bias)
    direction_max = pd.concat([max_long, max_short], axis=1).max(axis=1)
    
    # Capture ratio, avoid division by zero or infinite
    capture = actual / direction_max.replace(0, np.nan)
    capture = capture.replace([np.inf, -np.inf], np.nan)
    capture_clean = capture.dropna()
    
    if len(capture_clean) == 0:
        return {"median_capture": np.nan, "mean_capture": np.nan}
    
    return {
        "median_capture": float(capture_clean.median()),
        "mean_capture": float(capture_clean.mean()),
    }