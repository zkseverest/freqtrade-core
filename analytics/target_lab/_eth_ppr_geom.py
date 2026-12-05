"""
ETH-solo: РЕШАЮЩИЙ тест природы ppr_native_structural — momentum-эдж или геометрический артефакт пробоя?
Барьеры SL_long=prev_low, SL_short=prev_high. Если close пробил C1 (вне [prev_low,prev_high]),
один SL выбивается мгновенно → знак метки детерминирован геометрией, НЕ предсказанием.
Разбиваем OOS-2026 по зонам позиции close в C1 и смотрим DA(sign(ref),sign(target)) + баланс классов.
Внутри C1 DA→0.5 = эдж был геометрический (таргет мёртв как log_return). DA>0.6 внутри = реальный momentum.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_ppr_geom
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from target_lab.core.data import load_feather
from target_lab.targets import ppr_native_structural as pns
from target_lab._eth_model_ic import USERDATA, PAIR

H = 24


def zone_report(ref, y, label):
    print(f"\n### {label}")
    print(f"{'зона':<16}{'n_bars':>8}{'%±1':>8}{'frac+1':>9}{'frac-1':>9}{'DA':>8}{'DA_const':>10}{'edge':>8}")
    zones = {
        "breakout_up":   ref > 0.5,    # close > prev_high → short-SL мгновенно
        "inside_C1":    (ref > -0.5) & (ref < 0.5),  # оба барьера достижимы (чистый тест)
        "breakout_down": ref < -0.5,   # close < prev_low → long-SL мгновенно
    }
    for zname, zmsk in zones.items():
        yz = y[zmsk]
        sig = yz.abs() > 0
        n = int(zmsk.sum())
        if sig.sum() < 30:
            print(f"{zname:<16}{n:>8}  (мало ±1 баров)")
            continue
        frac_pm = float(sig.mean())
        fp = float((yz[sig] == 1).mean()); fm = float((yz[sig] == -1).mean())
        rz = ref[zmsk][sig]
        da = float((np.sign(rz) == np.sign(yz[sig])).mean())
        da_const = max(fp, fm)
        print(f"{zname:<16}{n:>8}{frac_pm:>8.2f}{fp:>9.3f}{fm:>9.3f}{da:>8.3f}{da_const:>10.3f}{da-da_const:>+8.3f}")


def main():
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    ref = pns.reference_feature(df, horizon=H)
    y = pns.compute(df, horizon=H)
    dts = pd.Series(df.index.tz_localize(None) if df.index.tz is not None else df.index, index=df.index)
    for label, msk in (("OOS-2026", dts >= pd.Timestamp("2026-01-01")),
                       ("OOS-2024", dts < pd.Timestamp("2025-01-01")),
                       ("train-2025", (dts >= pd.Timestamp("2025-01-01")) & (dts < pd.Timestamp("2026-01-01")))):
        m = msk & y.notna() & ref.notna()
        zone_report(ref[m], y[m], label)
    print("\nВЕРДИКТ: если inside_C1 edge≈0 (DA≈DA_const) на OOS → предсказуемость ppr_native_structural")
    print("= геометрия пробоя, НЕ торговое направление. Тогда direction на ETH 1h НЕ работает вовсе → 4h/волатильность.")


if __name__ == "__main__":
    main()
