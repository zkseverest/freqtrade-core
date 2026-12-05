"""
Валидация magnitude-таргета (forward path efficiency) на окне журнала v17/v18.

Отвечает на 2 вопроса:
  1. ЭТО НЕ ПСЕВДО-КЛАССИФИКАТОР? — диагностика распределения:
     доля точечной массы на границах (0/1), модальность, skew/kurt.
     Истинная регрессия = гладкое унимодальное распределение без спайков.
  2. ПРЕДСКАЗУЕМО ЛИ КАЧЕСТВО? — IC честных past-only vol-фич с будущей
     efficiency (vs ~0 IC направления). Фичи = аналоги топ-FI журнала.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab.analyze_magnitude
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from target_lab.targets import forward_efficiency

WINDOW = ("2026-01-01", "2026-05-01")   # окно журнала
H = 24
DATA = "/home/dev/trade/user-data-ai/data/binance/futures"
JOURNAL_PAIRS = ["XMR", "ADA", "DOGE", "AAVE", "SUSHI", "BAND", "SUI", "XRP", "LINK",
                 "BNB", "AVAX", "ETH", "IOTA", "DOT", "NEAR", "HBAR", "QTUM", "EGLD",
                 "ATOM", "BCH", "LTC", "TON", "BTC", "SOL", "ARPA", "1INCH", "TAO",
                 "OP", "ZEC", "FIL"]


def honest_vol_features(close: pd.Series) -> dict:
    """Past-only аналоги топ-FI журнала (1d_atr_pct, sm_vov_72, skew/kurt_168)."""
    ret = close.pct_change()
    rv24 = ret.rolling(24).std()
    return {
        "past_eff_h24":   forward_efficiency.reference_feature(close.to_frame("close"), H),
        "rv_24":          rv24,
        "vov_72":         rv24.rolling(72).std(),       # ≈ sm_vov_72
        "skew_168":       ret.rolling(168).skew(),      # ≈ sm_ret_skew_168
        "kurt_168":       ret.rolling(168).kurt(),      # ≈ sm_ret_kurt_168
    }


def _ic(f: pd.Series, t: pd.Series) -> float:
    d = pd.concat([f, t], axis=1).dropna()
    return spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0] if len(d) > 100 else np.nan


def main() -> None:
    files = {os.path.basename(f).replace("-1h-futures.feather", "").replace("_USDT_USDT", ""): f
             for f in glob.glob(f"{DATA}/*-1h-futures.feather")}

    dist_rows, ic_rows = [], []
    feat_names = ["past_eff_h24", "rv_24", "vov_72", "skew_168", "kurt_168"]

    for pair in JOURNAL_PAIRS:
        if pair not in files:
            continue
        df = pd.read_feather(files[pair])
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.set_index("date").sort_index().loc[WINDOW[0]:WINDOW[1]]
        close = df["close"]

        eff = forward_efficiency.compute(df[["close"]], H)
        e = eff.dropna()

        # --- 1. диагностика распределения ---
        dist_rows.append({
            "pair": pair,
            "mean": e.mean(), "std": e.std(),
            "p_at_0": float((e <= 0.001).mean()),   # точечная масса у 0
            "p_at_1": float((e >= 0.999).mean()),   # точечная масса у 1
            "skew": e.skew(), "kurt": e.kurtosis(),
        })

        # --- 2. IC vol-фич ---
        feats = honest_vol_features(close)
        row = {"pair": pair}
        for k in feat_names:
            row[k] = _ic(feats[k], eff)
        ic_rows.append(row)

    D = pd.DataFrame(dist_rows).set_index("pair")
    I = pd.DataFrame(ic_rows).set_index("pair")

    print("=" * 78)
    print("1. РАСПРЕДЕЛЕНИЕ efficiency — псевдо-классификатор ИЛИ истинная регрессия?")
    print("=" * 78)
    print(D.round(4).to_string())
    print(f"\nМЕДИАНА по парам: mean={D['mean'].median():.3f} std={D['std'].median():.3f} "
          f"масса@0={D['p_at_0'].median():.4f} масса@1={D['p_at_1'].median():.4f} "
          f"skew={D['skew'].median():+.2f} kurt={D['kurt'].median():+.2f}")
    pm = max(D['p_at_0'].median(), D['p_at_1'].median())
    print(f"Вердикт: точечная масса на границах = {pm:.1%}  → "
          f"{'ИСТИННАЯ регрессия (нет спайка/дисбаланса)' if pm < 0.05 else 'ОСТОРОЖНО: есть концентрация'}")

    print("\n" + "=" * 78)
    print("2. IC честных vol-фич → будущая efficiency  (порог: |IC|>0.04 ✅)")
    print("=" * 78)
    print(I.round(4).to_string())
    print("\nМЕДИАНА |IC| по парам:")
    for k in feat_names:
        v = I[k].dropna()
        n_ok = int((v.abs() > 0.04).sum())
        print(f"  {k:<14} median IC={v.median():+.4f}  |IC|med={v.abs().median():.4f}  "
              f"|IC|>0.04: {n_ok}/{len(v)} пар")
    best = I[feat_names].abs().median()
    print(f"\nСильнейшая фича: {best.idxmax()} (|IC|med={best.max():.4f})")
    print("Сравнение: directional momentum IC (наш прошлый прогон) ≈ 0 / слабый reversal.")
    print("Если |IC| magnitude-фич ≫ directional → КАЧЕСТВО предсказуемо, направление нет.")


if __name__ == "__main__":
    main()
