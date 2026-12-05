import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def basic_stats(target: pd.Series) -> dict:
    t = target.dropna()
    if len(t) == 0:
        return {"mean": np.nan, "std": np.nan, "skew": np.nan, "kurtosis": np.nan, "nan_pct": 100.0, "n": 0}
    return {
        "mean": float(t.mean()),
        "std": float(t.std()),
        "skew": float(t.skew()),
        "kurtosis": float(t.kurtosis()),
        "nan_pct": float(target.isna().sum() / len(target) * 100),
        "n": int(len(t)),
    }

def predictability(target: pd.Series, nlags: int = 10) -> dict:
    t = target.dropna()
    if len(t) < 2:
        return {f"acf_lag{lag}": np.nan for lag in [1,3,5,10]}
    # compute autocorrelation using numpy
    def autocorr(x, lag):
        if lag >= len(x):
            return np.nan
        return np.corrcoef(x[:-lag], x[lag:])[0,1]
    return {
        "acf_lag1": float(autocorr(t, 1)),
        "acf_lag3": float(autocorr(t, 3)),
        "acf_lag5": float(autocorr(t, 5)),
        "acf_lag10": float(autocorr(t, 10)),
        "max_abs_acf_1_5": float(np.nanmax(np.abs([autocorr(t,1), autocorr(t,3), autocorr(t,5)]))) if len(t) > 5 else np.nan,
    }

def information_coefficient(feature: pd.Series, target: pd.Series) -> float:
    df = pd.concat([feature, target], axis=1).dropna()
    if len(df) < 10:
        return float("nan")
    ic, _ = spearmanr(df.iloc[:, 0], df.iloc[:, 1])
    return float(ic)

def stability_by_quarter(pnl: pd.Series, periods_per_year: int) -> dict:
    p = pnl.dropna()
    if p.empty or len(p) < 10:
        return {"std_sharpe": np.nan, "mean_sharpe": np.nan, "n_periods": 0, "min_sharpe": np.nan, "max_sharpe": np.nan}
    sharpes = []
    # group by quarter
    for _, g in p.groupby(p.index.to_period('Q')):
        if g.std() > 0 and len(g) > 10:
            sharpes.append(g.mean() / g.std() * np.sqrt(periods_per_year))
    sharpes = np.array(sharpes)
    if len(sharpes) == 0:
        return {"std_sharpe": np.nan, "mean_sharpe": np.nan, "n_periods": 0, "min_sharpe": np.nan, "max_sharpe": np.nan}
    return {
        "std_sharpe": float(sharpes.std()),
        "mean_sharpe": float(sharpes.mean()),
        "n_periods": int(len(sharpes)),
        "min_sharpe": float(sharpes.min()),
        "max_sharpe": float(sharpes.max()),
    }