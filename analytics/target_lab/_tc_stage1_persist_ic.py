"""
TC Этап 1.1 — скрин предсказуемости regime_persistence (наивная автокорреляция).

Для 5 пар портфеля × горизонтов h12/h24/h48 считает IC между reference_feature
(persistence ЗА прошлые H баров) и target (persistence НА будущие H баров) при
бинарном определении режима sign(EMA20−EMA50). Это дешёвый предварительный
скрин: есть ли вообще автокорреляция «длительности тренда».

Запуск: PYTHONPATH=analytics .venv/bin/python -m target_lab._tc_stage1_persist_ic
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import regime_persistence

USERDATA = "/home/dev/trade/user-data-ai"
PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
HORIZONS = [12, 24, 48]
TIMERANGE = "20250101-20260101"


def main() -> None:
    print(f"{'pair':<16} {'h12':>9} {'h24':>9} {'h48':>9}")
    print("-" * 46)
    rows = {}
    for pair in PAIRS:
        df = load_feather(USERDATA, "binance", pair, "1h", "futures", TIMERANGE)
        ics = []
        for h in HORIZONS:
            tgt = regime_persistence.compute(df, ema_fast=20, ema_slow=50, horizon=h)
            feat = regime_persistence.reference_feature(df, ema_fast=20, ema_slow=50, horizon=h)
            ics.append(information_coefficient(feat, tgt))
        rows[pair] = ics
        print(f"{pair:<16} " + " ".join(f"{v:>9.4f}" for v in ics))

    # медиана по парам на каждом горизонте
    import numpy as np

    print("-" * 46)
    med = [float(np.median([rows[p][i] for p in PAIRS])) for i in range(len(HORIZONS))]
    print(f"{'MEDIAN':<16} " + " ".join(f"{v:>9.4f}" for v in med))


if __name__ == "__main__":
    main()
