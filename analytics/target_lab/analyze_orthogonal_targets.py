"""
Эмпирическая проверка матрицы гипотез "ортогональные пары таргетов" (BTC 1h).

Для каждого кандидата считаем compute() с параметрами из его MODEL_LAB/REWORK
конфигурации (см. CLAUDE-сессию), затем:
  1. Базовые метрики (для непротестированных — forward_efficiency)
  2. Полная Spearman-матрица корреляций между всеми кандидатами
  3. Подсветка 6 пар из матрицы гипотез + топ "сюрпризов" (низкая/высокая |corr|
     там, где её не ожидали)

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab.analyze_orthogonal_targets
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from target_lab.core.data import load_feather
from target_lab.targets import (
    atr_hit_21, forward_sharpe, forward_sortino, ema_distance_atr,
    extrema_smoothed, bb_width_change, atr_ratio, realized_vol_ratio,
    ema_slope_angle, forward_efficiency, excursion_atr, signed_abs_return,
    triple_barrier, abs_return,
)

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "BTC/USDT:USDT"
TF = "1h"
TIMERANGE = "20250101-20260101"

# Гипотезы из матрицы (имена должны совпадать с ключами TARGETS ниже)
HYPOTHESES = [
    ("1: atr_hit x fwd_sharpe",   "atr_hit_21",      "forward_sharpe_h24"),
    ("2: ema_dist x fwd_eff",     "ema_distance_atr","forward_efficiency_h24"),
    ("3: extrema x vol_regime",   "extrema_smoothed","atr_ratio_h12"),
    ("4: atr_hit x bb_width",     "atr_hit_21",      "bb_width_change_h12"),
    ("5: fwd_sharpe x excursion", "forward_sharpe_h24", "excursion_ratio_long_h24"),
    ("6: triple_barrier x slope", "triple_barrier",  "ema_slope_h16"),
]

# Зарегистрированные DOUBLE TARGETS стратегии PPRFreqAI_1h_ATR_DT
# (configs/dt_double_targets_btc_1h.yaml). T1 = направление, T2 = ортог. механизм.
DT_PAIRS = [
    ("DT-A: sharpe x atr_ratio",  "forward_sharpe_h24", "atr_ratio_h12"),
    ("DT-C: sharpe x abs_return", "forward_sharpe_h24", "abs_return_h24"),
    ("DT-D: sharpe x bb_width",   "forward_sharpe_h24", "bb_width_change_h12"),
    ("DT-B: sharpe x extrema",    "forward_sharpe_h24", "extrema_smoothed"),
]


def _ic(feature: pd.Series, target: pd.Series) -> float:
    d = pd.concat([feature, target], axis=1).dropna()
    if len(d) < 10:
        return float("nan")
    ic, _ = spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return float(ic)


def main() -> None:
    df = load_feather(USERDATA, "binance", PAIR, TF, "futures", TIMERANGE)
    print(f"Данные: {PAIR} {TF}  bars={len(df)}  {df.index[0]} -> {df.index[-1]}\n")

    targets = {}
    targets["atr_hit_21"] = atr_hit_21.compute(df, horizon=12, TP_K=2.0, SL_K=1.0)
    targets["forward_sharpe_h24"] = forward_sharpe.compute(df, horizon=24)
    targets["forward_sortino_h24"] = forward_sortino.compute(df, horizon=24)
    targets["ema_distance_atr"] = ema_distance_atr.compute(df, ema_period=50, horizon=16)
    targets["extrema_smoothed"] = extrema_smoothed.compute(df, order=12, time_stop_h=24)
    targets["bb_width_change_h12"] = bb_width_change.compute(df, bb_period=20, bb_std=2.0, horizon=12)
    targets["atr_ratio_h12"] = atr_ratio.compute(df, atr_period=14, horizon=12)
    targets["realized_vol_ratio_h12"] = realized_vol_ratio.compute(df, rv_period=14, horizon=12)
    targets["ema_slope_h16"] = ema_slope_angle.compute(df, ema_period=100, horizon=16)
    targets["forward_efficiency_h24"] = forward_efficiency.compute(df, horizon=24)
    targets["excursion_ratio_long_h24"] = excursion_atr.compute(df, horizon=24, mode="ratio", direction="long")
    targets["signed_abs_return_h12"] = signed_abs_return.compute(df, horizon=12, ema_period=50)
    targets["triple_barrier"] = triple_barrier.compute(df, horizon=12, TP_K=2.0)
    # abs_return — магнитуда хода (T2-кандидат DT-C, ES-совместим)
    targets["abs_return_h24"] = abs_return.compute(df, horizon=24, atr_period=14)

    # ---------- 0. forward_efficiency — индивидуальный IC (никогда не тестировался) ----------
    print("=" * 72)
    print("0. forward_efficiency_h24 — индивидуальный IC (untested ранее)")
    print("=" * 72)
    feat_eff = forward_efficiency.reference_feature(df, horizon=24)
    ic_eff = _ic(feat_eff, targets["forward_efficiency_h24"])
    stats = targets["forward_efficiency_h24"].dropna()
    print(f"IC(past_efficiency -> future_efficiency) = {ic_eff:+.4f}  "
          f"(порог: |IC|>0.04 ok, <0.02 плохо)")
    print(f"mean={stats.mean():.3f} std={stats.std():.3f} (диапазон [0,1])\n")

    # ---------- 1. Полная корреляционная матрица ----------
    print("=" * 72)
    print("1. SPEARMAN-МАТРИЦА КОРРЕЛЯЦИЙ МЕЖДУ ВСЕМИ КАНДИДАТАМИ")
    print("=" * 72)
    M = pd.DataFrame(targets).corr(method="spearman")
    print(M.round(2).to_string())
    print()

    # ---------- 2. Проверка 6 гипотез из матрицы ----------
    print("=" * 72)
    print("2. ПРОВЕРКА 6 ГИПОТЕЗ ИЗ МАТРИЦЫ")
    print("=" * 72)
    print(f"{'гипотеза':<32}{'corr':>8}  вывод")
    rows = []
    for label, a, b in HYPOTHESES:
        c = M.loc[a, b]
        rows.append((label, a, b, c))
        verdict = "ОРТОГОНАЛЬНЫ (|r|<0.2)" if abs(c) < 0.2 else (
                  "умеренно связаны (0.2-0.5)" if abs(c) < 0.5 else "ДУБЛИРУЮТ (|r|>0.5)")
        print(f"{label:<32}{c:>8.3f}  {verdict}")

    # ---------- 2b. Зарегистрированные DOUBLE TARGETS (PPRFreqAI_1h_ATR_DT) ----------
    print("\n" + "=" * 72)
    print("2b. DOUBLE TARGETS DT (configs/dt_double_targets_btc_1h.yaml)")
    print("=" * 72)
    print(f"{'пара':<30}{'corr':>8}  вердикт ортогональности")
    for label, a, b in DT_PAIRS:
        c = M.loc[a, b]
        verdict = "ОРТОГОНАЛЬНЫ (|r|<0.2) ✅" if abs(c) < 0.2 else (
                  "слабо анти-корр (0.2-0.5)" if abs(c) < 0.5 else "ДУБЛИРУЮТ (|r|>0.5) ❌")
        print(f"{label:<30}{c:>8.3f}  {verdict}")

    # ---------- 3. Топ-сюрпризы: самые низкие и высокие |corr| вне диагонали ----------
    print("\n" + "=" * 72)
    print("3. ВСЕ ПАРЫ ОТСОРТИРОВАНЫ ПО |corr| (топ-5 самых независимых)")
    print("=" * 72)
    pairs = []
    cols = M.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], M.iloc[i, j]))
    pairs.sort(key=lambda x: abs(x[2]))
    print(f"{'A':<26}{'B':<26}{'corr':>8}")
    for a, b, c in pairs[:5]:
        print(f"{a:<26}{b:<26}{c:>8.3f}")
    print("\n--- топ-5 самых дублирующих (|corr| наибольший) ---")
    for a, b, c in pairs[-5:][::-1]:
        print(f"{a:<26}{b:<26}{c:>8.3f}")


if __name__ == "__main__":
    main()
