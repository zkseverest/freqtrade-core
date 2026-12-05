"""
ETH-solo: расширение direction-overlay под H=8-12 (целевой горизонт трейда).
Сравнивает структурные/импульс/EMA-режим/комбо предикторы по directional accuracy
на barrier-таргете ppr_native_structural (H=8,12), ТОЛЬКО inside-C1 (без геометрии пробоя), OOS 2024/2026.
Комбо: DA на барах где сигналы СОГЛАСНЫ + coverage (точность vs частота).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_dir_overlay
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from target_lab.core.data import load_feather
from target_lab.targets import ppr_native_structural as pns
from target_lab._eth_model_ic import USERDATA, PAIR


def main():
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    c, h, l = df["close"], df["high"], df["low"]
    ph, pl = h.shift(1), l.shift(1)
    c1_range = (ph - pl).replace(0, np.nan)
    c1_pos = (c - pl) / c1_range - 0.5
    inside = (c1_pos > -0.5) & (c1_pos < 0.5)

    def rng_pos(n):
        lo, hi = l.rolling(n).min(), h.rolling(n).max()
        return (c - lo) / (hi - lo).replace(0, np.nan) - 0.5

    roc4, roc8 = c.pct_change(4), c.pct_change(8)
    ema9_21 = c.ewm(span=9, adjust=False).mean() - c.ewm(span=21, adjust=False).mean()
    close_ema20 = c - c.ewm(span=20, adjust=False).mean()

    preds = {
        "C1_pos": c1_pos, "range_pos_3": rng_pos(3), "range_pos_6": rng_pos(6),
        "roc_4": roc4, "roc_8": roc8, "ema9_21": ema9_21, "close_ema20": close_ema20,
    }
    combos = {
        "C1 ∧ roc4": (c1_pos, roc4),
        "C1 ∧ ema9_21": (c1_pos, ema9_21),
        "C1 ∧ roc4 ∧ ema": None,  # тройной — особый случай ниже
    }

    dts = pd.Series(df.index.tz_localize(None) if df.index.tz is not None else df.index, index=df.index)
    periods = {"2024": dts < pd.Timestamp("2025-01-01"), "2026": dts >= pd.Timestamp("2026-01-01")}

    for H in (8, 12):
        y = pns.compute(df, horizon=H)
        print(f"\n========== H={H} (barrier inside-C1, DA направления) ==========")
        print(f"{'predictor':<18}{'DA_2024':>9}{'n24':>7}{'DA_2026':>9}{'n26':>7}{'cov%':>7}")
        for name, p in preds.items():
            row = f"{name:<18}"
            for per, pm in periods.items():
                m = pm & inside & (y.abs() > 0) & p.notna()
                da = float((np.sign(p[m]) == np.sign(y[m])).mean()) if m.sum() else np.nan
                row += f"{da:>9.3f}{int(m.sum()):>7}"
            print(row)
        # комбо: согласие знаков
        for cname, pair in combos.items():
            row = f"{cname:<18}"
            cov_last = np.nan
            for per, pm in periods.items():
                base = pm & inside & (y.abs() > 0)
                if cname == "C1 ∧ roc4 ∧ ema":
                    agree = base & (np.sign(c1_pos) == np.sign(roc4)) & (np.sign(c1_pos) == np.sign(ema9_21))
                else:
                    a, b = pair
                    agree = base & (np.sign(a) == np.sign(b)) & a.notna() & b.notna()
                da = float((np.sign(c1_pos[agree]) == np.sign(y[agree])).mean()) if agree.sum() else np.nan
                cov_last = agree.sum() / base.sum() if base.sum() else np.nan
                row += f"{da:>9.3f}{int(agree.sum()):>7}"
            print(row + f"{100*cov_last:>7.0f}")
    print("\nИщем: predictor/комбо с DA выше C1_pos на ОБОИХ OOS. Комбо ценно если DA↑ при cov не слишком низком (>30%).")


if __name__ == "__main__":
    main()
