"""
Претест B5 (ветка FeatureSources, Ф3 п.4) — information diffusion BTC→ETH.

Гипотеза (§4): BTC ведёт альты (лаг минуты–часы). Тест: ПОСЛЕ импульса BTC (|ret_1h|>2·ATR_BTC)
догоняет ли ETH — движется ли ETH в ту же сторону следующие 4h.
  условие  = |btc_ret_1h| > 2·atr_btc_pct  (импульс-бар BTC, известен на закрытии)
  направление = sign(btc_ret_1h)
  исход    = знак forward-return ETH за H часов ПОСЛЕ бара (чисто будущее, без lookahead)
  DA       = доля совпадений; сравнение с безусловной DA той же гипотезы «ETH↔знак BTC».

Порог крит. B (§2): DA≥0.55 на 3/3 периодах (2024H2/2025/2026H1) при ≥100 событий. <100 = underpowered.
BTC-фьючерс на диске с 2024-07 → период «2024» = 2024-07-01…2025-01-01 (H2). Основной H=4; +робастность.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_crossmarket_b5
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather

U = "/home/dev/trade/user-data-ai"
PERIODS = [("2024H2", "2024-07-01", "2025-01-01"),
           ("2025", "2025-01-01", "2026-01-01"),
           ("2026H1", "2026-01-01", "2026-05-28")]


def _atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + 1e-9)


def main() -> None:
    btc = load_feather(U, "binance", "BTC/USDT:USDT", "1h", "futures", "20240101-20260630")
    eth = load_feather(U, "binance", "ETH/USDT:USDT", "1h", "futures", "20240101-20260630")
    idx = btc.index.intersection(eth.index)
    btc, eth = btc.loc[idx], eth.loc[idx]

    btc_ret1 = btc["close"].pct_change(1)
    atr_btc = _atr_pct(btc)
    impulse = btc_ret1.abs() > 2.0 * atr_btc          # импульс-бар BTC
    direction = np.sign(btc_ret1)                     # сторона импульса

    def _da(H: int, mask: pd.Series) -> tuple[float, int]:
        fwd = np.sign(eth["close"].shift(-H) - eth["close"])
        m = mask & direction.ne(0) & fwd.notna()
        n = int(m.sum())
        if n == 0:
            return float("nan"), 0
        return float((direction[m] * fwd[m] > 0).mean()), n

    print(f"\n{'='*70}\nB5: диффузия BTC→ETH (порог DA≥0.55 на 3/3, ≥100 соб.)\n{'='*70}")
    for H in (1, 4, 8):
        print(f"\n=== H={H}h ===")
        rows = []
        for pn, a, b in PERIODS:
            pm = (idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC"))
            da, n = _da(H, impulse & pm)
            base, _ = _da(H, pm)                       # безусловно (все бары периода)
            flag = "✅" if (da >= 0.55 and n >= 100) else ("⚠underpow" if n < 100 else "✗<0.55")
            print(f"  {pn:7} импульс-DA={da:.3f} (n={n:4d})  vs безусл {base:.3f}   {flag}")
            rows.append((da, n))
        ok = all((da >= 0.55 and n >= 100) for da, n in rows)
        under = any(n < 100 for da, n in rows)
        print(f"  → {'SUCCESS(B5)' if ok else 'UNDERPOWERED' if under else 'не проходит (DA<0.55)'}")


if __name__ == "__main__":
    main()
