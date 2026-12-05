"""Э8 шаг 1: калибровка порогов MAE-вето по дампам предсказаний dual-модели.

Порог MAE — фильтр поверх ГОТОВЫХ предсказаний, поэтому распределение `&-mae` и доля отсева
считаются офлайн, без переобучения. ⚠️ Деньги офлайн считать нельзя: при max_open_trades=1
отсечённый вход освобождает слот и в него заходит сделка, которой в исходном прогоне не было
(правило «скрин ≠ прогон», дважды оплаченное линией — onset и RR2.5). Отсюда: здесь ТОЛЬКО
выбор порогов под целевой отсев, деньги — money-прогоны шага 2.

Распределение снимается на барах, где вето реально работает: паттерн-гейт активен
И P(tp) > cls_tp_min (иначе доли отсева считались бы по нерелевантной популяции).

Usage (в контейнере): python3 sol_mae_calib.py [identifier] [cls_tp_min]
"""
from __future__ import annotations

import glob
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

USER = "/freqtrade/user_data"
IDENT = sys.argv[1] if len(sys.argv) > 1 else "sol_dual_ctl"
try:
    THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.714
except ValueError:
    # импорт сканером стратегий freqtrade: в argv аргументы freqtrade, не скрипта
    IDENT, THR = "sol_dual_ctl", 0.714
TARGET_CUTS = (10, 25, 40)  # целевые доли отсева, %


def ichimoku_gates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1:1 с `IchimokuSOL._ichimoku_gates`."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    sa, sb = (tenkan + kijun) / 2.0, (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    top = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
    bot = pd.concat([sa.shift(26), sb.shift(26)], axis=1).min(axis=1)
    return ((c > top) & (tenkan > kijun) & (c > c.shift(26)),
            (c < bot) & (tenkan < kijun) & (c < c.shift(26)))


def main() -> None:
    files = sorted(glob.glob(f"{USER}/models/{IDENT}/backtesting_predictions/*.feather"))
    if not files:
        print(f"{IDENT}: дампов нет")
        return
    pred = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"], utc=True)
    print(f"колонки дампа: {list(pred.columns)}")
    if "&-mae" not in pred.columns:
        print("!! колонки '&-mae' нет — MAE-голова не обучалась, программа Э8 стоп")
        return

    df = pd.read_feather(
        f"{USER}/data/binance/futures/SOL_USDT_USDT-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    gl, gs = ichimoku_gates(df)
    pat = (gl.fillna(False) | gs.fillna(False)).rename("pat")

    m = pred.set_index("date").join(pat, how="inner")
    pcol = "tp" if "tp" in m.columns else None
    sel = np.array(m["pat"].to_numpy(bool), copy=True)
    if pcol:
        sel = sel & (m[pcol].to_numpy(float) > THR)
    mae = m["&-mae"].to_numpy(float)
    v = mae[sel & np.isfinite(mae)]
    print(f"\nбаров под вето (паттерн И P(tp)>{THR}): {len(v)} из {len(m)}")
    if len(v) < 50:
        print("!! слишком мало — проверь порог/гейт")
        return
    print(f"pred_mae: mean={v.mean():.3f} std={v.std():.3f} "
          f"min={v.min():.3f} max={v.max():.3f}")

    print("\nпорог → доля ОТСЕВА (pred_mae >= порога):")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4):
        print(f"  {t:.2f} → отсев {100.0 * (v >= t).mean():5.1f}%  "
              f"(останется {int((v < t).sum())} баров)")

    print(f"\nрекомендуемые пороги под целевой отсев {TARGET_CUTS}:")
    picks = []
    for c in TARGET_CUTS:
        t = float(np.percentile(v, 100 - c))
        picks.append(round(t, 2))
        print(f"  отсев ~{c}% → mae_veto_max = {t:.2f}")
    print(f"\nдля шага 2: {picks}")
    print("⚠️ фактическое N после вето будет ОТЛИЧАТЬСЯ от «останется баров» — "
          "занятость позиции перераспределяет входы (скрин ≠ прогон)")


if __name__ == "__main__":
    main()
