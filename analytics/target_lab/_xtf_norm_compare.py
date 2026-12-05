"""Сравнение price_trajectory СЫРОЙ vs ATR-нормированной по ТФ (медиана IC, 5 пар)."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import price_trajectory as pt

USERDATA = "/home/dev/trade/user-data-ai"
PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
TFS = ["15m", "1h", "4h", "1d"]
MODES = ["slope", "mono", "h24"]


def ic(df, mode, norm):
    return information_coefficient(
        pt.reference_feature(df, mode=mode, normalize=norm),
        pt.compute(df, mode=mode, normalize=norm),
    )


def main() -> None:
    for norm in (False, True):
        tag = "ATR-НОРМИРОВАННАЯ" if norm else "СЫРАЯ (clip)"
        print(f"\n### price_trajectory — {tag}  (медиана IC по 5 парам)")
        print(f"{'TF':<6}" + "".join(f"{'traj_'+m:>12}" for m in MODES))
        for tf in TFS:
            vals = {m: [] for m in MODES}
            for p in PAIRS:
                try:
                    df = load_feather(USERDATA, "binance", p, tf, "futures", "20250101-20260101")
                except Exception:
                    continue
                for m in MODES:
                    vals[m].append(ic(df, m, norm))
            print(f"{tf:<6}" + "".join(f"{np.median(vals[m]):>12.4f}" for m in MODES))


if __name__ == "__main__":
    main()
