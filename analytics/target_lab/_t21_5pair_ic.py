"""T21 price_trajectory — IC по 5 парам портфеля (reference→target)."""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import price_trajectory

USERDATA = "/home/dev/trade/user-data-ai"
PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
MODES = ["slope", "mono", "h12", "h24", "h36", "h48"]


def main() -> None:
    data = {p: load_feather(USERDATA, "binance", p, "1h", "futures", "20250101-20260101") for p in PAIRS}
    print(f"{'pair':<8}" + "".join(f"{m:>9}" for m in MODES))
    rows = {}
    for p in PAIRS:
        rec = {}
        for m in MODES:
            tgt = price_trajectory.compute(data[p], mode=m)
            ref = price_trajectory.reference_feature(data[p], mode=m)
            rec[m] = information_coefficient(ref, tgt)
        rows[p] = rec
        print(f"{p.split('/')[0]:<8}" + "".join(f"{rec[m]:>9.4f}" for m in MODES))
    print("-" * (8 + 9 * len(MODES)))
    print(f"{'MEDIAN':<8}" + "".join(f"{np.median([rows[p][m] for p in PAIRS]):>9.4f}" for m in MODES))


if __name__ == "__main__":
    main()
