"""Верификация порта _named_target (стратегия DT) против канонических модулей Target Lab.
Высокий Spearman = формула портирована верно."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pandas_ta as pta
from scipy.stats import spearmanr

from target_lab.core.data import load_feather
from target_lab.targets import ema_slope_angle, excursion_atr, price_trajectory, regime_persistence, sign_flip_rate, signed_abs_return

df = load_feather("/home/dev/trade/user-data-ai", "binance", "BTC/USDT:USDT", "1h", "futures", "20250101-20260101")
c, h, l = df["close"], df["high"], df["low"]
N, EPS = 24, 1e-9
atr = pta.atr(h, l, c, length=14)
atr_pct = (atr / c).clip(lower=EPS)
TRAJ = [12, 24, 36, 48]


def sp(a, b):
    m = pd.concat([pd.Series(np.asarray(a), index=c.index), pd.Series(np.asarray(b), index=c.index)], axis=1).dropna()
    return spearmanr(m.iloc[:, 0], m.iloc[:, 1]).correlation


# --- порт _named_target (копия формул стратегии) ---
ema = c.ewm(span=50, adjust=False).mean()
port = {}
port["ema_slope_angle"] = np.sin(np.arctan(((ema.shift(-N) - ema) / ema / N) / atr_pct))
direction = np.sign((ema - ema.shift(5)) / ema.shift(5))
port["signed_abs_return"] = (np.abs(np.log(c.shift(-N) / c)) / atr_pct).clip(upper=5.0) * direction
rets = {p: ((c.shift(-p) / c - 1.0) / atr_pct).clip(-20, 20) for p in TRAJ}
hc = np.array(TRAJ, float) - np.mean(TRAJ)
port["traj_slope"] = sum(hc[i] * rets[TRAJ[i]] for i in range(4)) / float((hc ** 2).sum())
same = sum((np.sign(rets[p]) == np.sign(rets[48])).astype(float) for p in TRAJ) / 4
port["traj_mono"] = rets[48] * same
ef, es = c.ewm(span=50, adjust=False).mean(), c.ewm(span=200, adjust=False).mean()
regime = np.sign(ef - es)
port["regime_persistence"] = sum((regime.shift(-k) == regime).astype(float) for k in range(1, N + 1)) / N
s = np.sign(c.pct_change())
port["sign_flip_rate"] = sum((s.shift(-(j + 1)) != s.shift(-j)).astype(float) for j in range(1, N)) / (N - 1)
port["excursion_mfe"] = ((h.rolling(N).max().shift(-N) - c) / atr).clip(lower=0, upper=6.0)

# --- канонические модули ---
canon = {
    "ema_slope_angle": ema_slope_angle.compute(df, ema_period=50, horizon=N),
    "signed_abs_return": signed_abs_return.compute(df, horizon=N, ema_period=50),
    "traj_slope": price_trajectory.compute(df, mode="slope", normalize=True),
    "traj_mono": price_trajectory.compute(df, mode="mono", normalize=True),
    "regime_persistence": regime_persistence.compute(df, ema_fast=50, ema_slow=200, horizon=N),
    "sign_flip_rate": sign_flip_rate.compute(df, horizon=N),
    "excursion_mfe": excursion_atr.compute(df, horizon=N, mode="mfe", direction="long", atr_period=14),
}

print(f"{'target':<20}{'Spearman(port vs canon)':>26}")
for k in port:
    print(f"{k:<20}{sp(port[k], canon[k]):>26.4f}")
