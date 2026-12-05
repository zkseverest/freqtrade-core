"""
Честный анализ семейства Forward Sharpe / Sortino на BTC 1h.

НЕ использует тавтологический оракул (см. forward_sharpe.py / forward_sortino.py).
Меряет только то, что реально достижимо моделью:
  1. IC: корреляция past-only фичи с будущим таргетом (Spearman).
  2. Кросс-горизонтную корреляцию таргетов (нужна ли пара h12+h24, или они дублируют).
  3. Честную направленную точность AND-фильтра: если прошлый моментум бычий
     на ОБОИХ горизонтах — растёт ли реально цена дальше (vs базовая частота).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab.analyze_joint_sharpe
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from target_lab.core.data import load_feather
from target_lab.targets import forward_sharpe, forward_sortino

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "BTC/USDT:USDT"
TF = "1h"
TIMERANGE = "20240101-20260101"
HORIZONS = [12, 24]


def fwd_net_return(close: pd.Series, h: int) -> pd.Series:
    """Будущий нетто-возврат за h баров (для честной направленной проверки)."""
    return close.pct_change(h).shift(-h)


def main() -> None:
    df = load_feather(USERDATA, "binance", PAIR, TF, "futures", TIMERANGE)
    close = df["close"]
    print(f"Данные: {PAIR} {TF}  bars={len(df)}  {df.index[0]} → {df.index[-1]}\n")

    # --- собираем таргеты (future) и фичи (past) ---
    tgt, feat, fnet = {}, {}, {}
    for h in HORIZONS:
        tgt[("sharpe", h)] = forward_sharpe.compute(df, horizon=h)
        tgt[("sortino", h)] = forward_sortino.compute(df, horizon=h)
        feat[("sharpe", h)] = forward_sharpe.reference_feature(df, horizon=h)
        feat[("sortino", h)] = forward_sortino.reference_feature(df, horizon=h)
        fnet[h] = fwd_net_return(close, h)

    # ---------- 1. Честный IC (past feature → future target) ----------
    print("=" * 68)
    print("1. ЧЕСТНЫЙ IC  (Spearman: прошлая фича → будущий таргет того же семейства)")
    print("=" * 68)
    print(f"{'таргет':<18}{'IC(свой past)':>16}{'IC(past sharpe h24)':>22}")
    past_sh24 = feat[("sharpe", 24)]
    for fam in ("sharpe", "sortino"):
        for h in HORIZONS:
            t = tgt[(fam, h)]
            ic_self = _ic(feat[(fam, h)], t)
            ic_cross = _ic(past_sh24, t)
            print(f"{fam+'_h'+str(h):<18}{ic_self:>16.4f}{ic_cross:>22.4f}")
    print("Порог агента 05: |IC|>0.04 ✅ | 0.02–0.04 ⚠️ | <0.02 ❌\n")

    # ---------- 2. Кросс-горизонтная корреляция таргетов ----------
    print("=" * 68)
    print("2. КОРРЕЛЯЦИЯ ТАРГЕТОВ  (нужна ли пара h12+h24 или они дублируют?)")
    print("=" * 68)
    cols = {f"{fam}_h{h}": tgt[(fam, h)] for fam in ("sharpe", "sortino") for h in HORIZONS}
    M = pd.DataFrame(cols).corr(method="spearman")
    print(M.round(3).to_string())
    sh1224 = M.loc["sharpe_h12", "sharpe_h24"]
    print(f"\nSharpe h12 ↔ h24 (Spearman): {sh1224:.3f}  "
          f"→ {'СИЛЬНО дублируют, AND даёт мало' if sh1224 > 0.8 else 'умеренно, AND фильтрует'}")
    sortino_vs_sharpe = M.loc["sharpe_h24", "sortino_h24"]
    print(f"Sharpe h24 ↔ Sortino h24:    {sortino_vs_sharpe:.3f}  "
          f"→ {'почти идентичны (Sortino не добавляет)' if sortino_vs_sharpe > 0.9 else 'Sortino отличается'}\n")

    # ---------- 3. Честный AND-фильтр (направленная точность) ----------
    print("=" * 68)
    print("3. ЧЕСТНЫЙ AND-ФИЛЬТР  (past-моментум бычий на ОБОИХ гориз. → реально вверх?)")
    print("=" * 68)
    ps12, ps24 = feat[("sharpe", 12)], feat[("sharpe", 24)]
    th12 = 0.5 * ps12.std()
    th24 = 0.5 * ps24.std()

    # базовые частоты роста
    base12 = (fnet[12] > 0).mean()
    base24 = (fnet[24] > 0).mean()
    print(f"Базовая частота роста: P(up|h12)={base12:.3f}  P(up|h24)={base24:.3f}\n")

    scenarios = {
        "past h12 бычий":            (ps12 > th12),
        "past h24 бычий":            (ps24 > th24),
        "AND: оба бычьи (h12&h24)":  (ps12 > th12) & (ps24 > th24),
        "OR: хотя бы один бычий":    (ps12 > th12) | (ps24 > th24),
    }
    print(f"{'сценарий входа':<28}{'n_bars':>8}{'%bars':>8}{'WR(h24)':>9}{'edge':>8}")
    for label, sig in scenarios.items():
        s = sig.reindex(close.index).fillna(False)
        n = int(s.sum())
        if n == 0:
            continue
        wr = (fnet[24][s] > 0).mean()
        print(f"{label:<28}{n:>8}{100*n/len(s):>7.1f}%{wr:>9.3f}{wr-base24:>+8.3f}")
    print("\nedge = WR(h24) − базовая частота. >0 → моментум-согласие реально помогает.")
    print("Если AND-edge ≈ OR-edge ≈ 0 → горизонты не дают направленного преимущества.\n")


def _ic(feature: pd.Series, target: pd.Series) -> float:
    d = pd.concat([feature, target], axis=1).dropna()
    if len(d) < 10:
        return float("nan")
    ic, _ = spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    return float(ic)


if __name__ == "__main__":
    main()
