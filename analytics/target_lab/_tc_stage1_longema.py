"""
TC Этап 1 (расширение) — длинные EMA + непрерывные трендовые таргеты.

Проверяет гипотезу: на 1h трендовый сигнал не нашёлся при коротких EMA (20/50);
возможно, длинные EMA (24/100, 50/200) и НЕПРЕРЫВНЫЙ угол наклона дадут предсказуемость.

Части:
  A. ema_slope_angle — будущий угол наклона EMA (непрерывный, знаковый трендовый таргет).
     IC = автокорреляция «крутизны/направления тренда» (текущий угол → будущий угол).
     Перебор: EMA ∈ {20,50,100,200} × горизонт ∈ {24,48,72}.
  B. Бинарная regime_persistence при ДЛИННЫХ EMA: (20/50),(24/100),(50/200) × h {24,48,72}.
  C. Прочие трендовые таргеты (IC reference→target): trailing_stop_2rr, forward_sortino,
     multi_trajectory(slope). Их reference = прошлый momentum → тест «инерция предсказуема?».

Запуск: PYTHONPATH=analytics .venv/bin/python -m target_lab._tc_stage1_longema
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import ema_slope_angle, forward_sortino, multi_trajectory, trailing_stop_2rr

USERDATA = "/home/dev/trade/user-data-ai"
PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
SHORT = {p: p.split("/")[0] for p in PAIRS}
TIMERANGE = "20250101-20260101"


def med(vals: list[float]) -> float:
    return float(np.median(vals))


def main() -> None:
    data = {p: load_feather(USERDATA, "binance", p, "1h", "futures", TIMERANGE) for p in PAIRS}

    # ── A. ema_slope_angle: EMA × горизонт ─────────────────────────────────────
    print("\n" + "=" * 72)
    print("A. ema_slope_angle — IC текущий_угол→будущий_угол (медианы по 5 парам)")
    print("   строки = период EMA, столбцы = горизонт")
    print("=" * 72)
    emas = [20, 50, 100, 200]
    hs = [24, 48, 72]
    print(f"{'EMA':<6}" + "".join(f"{'h'+str(h):>10}" for h in hs))
    for e in emas:
        row = []
        for h in hs:
            ics = []
            for p in PAIRS:
                tgt = ema_slope_angle.compute(data[p], ema_period=e, horizon=h)
                ref = ema_slope_angle.reference_feature(data[p], ema_period=e)
                ics.append(information_coefficient(ref, tgt))
            row.append(med(ics))
        print(f"{e:<6}" + "".join(f"{v:>10.4f}" for v in row))

    # ── B. бинарная persistence при длинных EMA ────────────────────────────────
    print("\n" + "=" * 72)
    print("B. regime_persistence (binary) при длинных EMA — IC reference→future (режим≠0)")
    print("=" * 72)

    def persist_pair(close: pd.Series, ef: int, es: int, H: int):
        r = np.sign((close.ewm(span=ef, adjust=False).mean() - close.ewm(span=es, adjust=False).mean()).values)
        n = len(r)
        tgt = np.full(n, np.nan)
        ref = np.full(n, np.nan)
        for t in range(n - H):
            if not np.isnan(r[t]):
                fut = r[t + 1 : t + 1 + H]
                if not np.isnan(fut).any():
                    tgt[t] = np.mean(fut == r[t])
        for t in range(H, n):
            if not np.isnan(r[t]):
                past = r[t - H : t]
                if not np.isnan(past).any():
                    ref[t] = np.mean(past == r[t])
        defined = r != 0
        return (
            pd.Series(ref, index=close.index).where(defined),
            pd.Series(tgt, index=close.index).where(defined),
        )

    pairs_ema = [(20, 50), (24, 100), (50, 200)]
    print(f"{'EMA':<10}" + "".join(f"{'h'+str(h):>10}" for h in hs))
    for ef, es in pairs_ema:
        row = []
        for h in hs:
            ics = []
            for p in PAIRS:
                ref, tgt = persist_pair(data[p]["close"], ef, es, h)
                ics.append(information_coefficient(ref, tgt))
            row.append(med(ics))
        print(f"{ef}/{es:<6}" + "".join(f"{v:>10.4f}" for v in row))

    # ── C. прочие трендовые таргеты (IC reference→target) ──────────────────────
    print("\n" + "=" * 72)
    print("C. прочие трендовые таргеты — IC reference→target (медианы по 5 парам)")
    print("=" * 72)
    print(f"{'target':<24}{'h24':>10}{'h48':>10}")
    specs = {
        "trailing_stop_2rr(long)": lambda df, h: (
            trailing_stop_2rr.reference_feature(df, horizon=h, direction="long"),
            trailing_stop_2rr.compute(df, horizon=h, direction="long"),
        ),
        "forward_sortino": lambda df, h: (
            forward_sortino.reference_feature(df, horizon=h),
            forward_sortino.compute(df, horizon=h),
        ),
        "multi_trajectory(slope)": lambda df, h: (
            multi_trajectory.reference_feature(df, horizon=h, mode="slope"),
            multi_trajectory.compute(df, horizon=h, mode="slope"),
        ),
    }
    for name, fn in specs.items():
        row = []
        for h in [24, 48]:
            ics = []
            for p in PAIRS:
                try:
                    ref, tgt = fn(data[p], h)
                    ics.append(information_coefficient(ref, tgt))
                except Exception as ex:  # noqa: BLE001
                    ics.append(float("nan"))
            row.append(med(ics))
        print(f"{name:<24}" + "".join(f"{v:>10.4f}" for v in row))


if __name__ == "__main__":
    main()
