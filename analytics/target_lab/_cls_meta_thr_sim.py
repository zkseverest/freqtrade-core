"""
Оффлайн-свип порога min_proba для PPR_CLS_Money (S2) из feather-предсказаний S1.

Зачем: рефит в докере ~3ч/прогон (purge_old_models инвалидирует реюз при смене конфига).
Предсказания S1 сохранены per-окно (models/cls_meta_6p_v1/backtesting_predictions/) —
свип порога = чистая симуляция входов/выходов поверх ГОТОВЫХ P(mwin). Секунды на сетку.

Механика симуляции = зеркало движка CLSFreqAI (meta):
  вход: PPR-бар t (формулы = analytics/signals/ppr_*) & do_predict==1 & P(mwin)[t] > thr
        → fill по open[t+1]; SL = fill − 1×ATR14[t] (long), TP = fill + 2×ATR14[t]
  выход: SL по вику (приоритет, консервативно) → TP по вику → тайм-экзит 20h по close
  1 позиция на пару; fee 0.0005×2. Long и short раздельно (ячейки матрицы).

⚠️ Это ранжирующий свип: финальные кандидаты подтверждаются реальным бэктестом.
Валидация: thr=0.50 сравнивается с фактической матрицей S1 (543 сделки).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._cls_meta_thr_sim
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd

# identifier периода — аргументом (cls_meta_6p_v1 = 2025 | cls_meta_6p_2026h1 | cls_meta_6p_2024)
_IDENT = sys.argv[1] if len(sys.argv) > 1 else "cls_meta_6p_v1"
MODELS = f"/home/dev/trade/user-data-ai/models/{_IDENT}/backtesting_predictions"
DATA = "/home/dev/trade/user-data-ai/data/binance/futures"
PAIRS = ["ETH", "AAVE", "XMR", "XRP", "SUI", "BCH"]
THRESHOLDS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
SL_MULT, TP_MULT, MAX_H = 1.0, 2.0, 20
FEE_RT = 0.001  # 0.05% × 2 стороны


def load_preds(pair: str) -> pd.DataFrame:
    """Конкат предсказаний всех окон пары, дедуп по date."""
    files = sorted(glob.glob(f"{MODELS}/cb_{pair.lower()}_*_prediction.feather"))
    df = pd.concat([pd.read_feather(f) for f in files])
    return df.drop_duplicates("date").set_index("date").sort_index()


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR по Уайлдеру (как talib.ATR в движке)."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def ppr_gates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    ph, pl, pc, po = h.shift(1), l.shift(1), c.shift(1), o.shift(1)
    p2l, p2h = l.shift(2), h.shift(2)
    lg = (pc < po) & (pl < p2l) & (c > o) & (c > ph) & (l >= pl)
    sh = (pc > po) & (ph > p2h) & (c < o) & (c < pl) & (h <= ph)
    return lg.fillna(False), sh.fillna(False)


def simulate(df: pd.DataFrame, signal: pd.Series, is_short: bool) -> list[float]:
    """Возврат списка pct-результатов сделок (с fee). Одна позиция за раз."""
    o = df["open"].values; h = df["high"].values; l = df["low"].values; c = df["close"].values
    atr = df["atr"].values; sig = signal.values
    n = len(df); res = []; j_free = 0
    for t in range(n - 1):
        if t + 1 < j_free or not sig[t] or not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        entry = o[t + 1]
        a = atr[t]
        sl = entry + SL_MULT * a if is_short else entry - SL_MULT * a
        tp = entry - TP_MULT * a if is_short else entry + TP_MULT * a
        exit_px = None
        j_end = min(t + 1 + MAX_H, n - 1)
        for j in range(t + 1, j_end + 1):
            if is_short:
                if h[j] >= sl: exit_px = max(sl, o[j]) if o[j] > sl else sl; break
                if l[j] <= tp: exit_px = tp; break
            else:
                if l[j] <= sl: exit_px = min(sl, o[j]) if o[j] < sl else sl; break
                if h[j] >= tp: exit_px = tp; break
        else:
            j = j_end; exit_px = c[j]
        if exit_px is None:
            j = j_end; exit_px = c[j]
        pct = (entry - exit_px) / entry if is_short else (exit_px - entry) / entry
        res.append(pct - FEE_RT)
        j_free = j + 1
    return res


def pf(rets: list[float]) -> float:
    w = sum(r for r in rets if r > 0); lo = -sum(r for r in rets if r < 0)
    return w / lo if lo > 0 else float("inf")


def main() -> None:
    print(f"\n### CLS-meta S2: оффлайн-свип порога · 2025 · SL {SL_MULT}×ATR / TP {TP_MULT}×ATR / "
          f"тайм {MAX_H}h · fee {FEE_RT:.3%} RT")
    hdr = f"{'пара':<6}{'напр':<7}" + "".join(f"{'@'+str(t):>16}" for t in THRESHOLDS)
    print(f"{'':6}{'':7}" + "".join(f"{'N/WR%/PF':>16}" for _ in THRESHOLDS))
    print(hdr); print("-" * len(hdr))

    totals = {(t, d): [] for t in THRESHOLDS for d in ("long", "short")}
    for pair in PAIRS:
        preds = load_preds(pair)
        ohlc = pd.read_feather(f"{DATA}/{pair}_USDT_USDT-1h-futures.feather")
        ohlc = ohlc.set_index("date").sort_index()
        df = ohlc.join(preds[["mwin", "do_predict"]], how="inner")
        df["atr"] = wilder_atr(df)
        lg, sh = ppr_gates(df)
        base_l = lg & (df["do_predict"] == 1)
        base_s = sh & (df["do_predict"] == 1)
        for d, base in (("long", base_l), ("short", base_s)):
            row = f"{pair:<6}{d:<7}"
            for thr in THRESHOLDS:
                rets = simulate(df, base & (df["mwin"] > thr), is_short=(d == "short"))
                totals[(thr, d)] += rets
                wr = 100 * np.mean([r > 0 for r in rets]) if rets else 0
                row += f"{len(rets):>5}/{wr:>4.0f}/{pf(rets):>5.2f}"
            print(row)
    print("-" * len(hdr))
    for d in ("long", "short"):
        row = f"{'ИТОГО':<6}{d:<7}"
        for thr in THRESHOLDS:
            rets = totals[(thr, d)]
            wr = 100 * np.mean([r > 0 for r in rets]) if rets else 0
            row += f"{len(rets):>5}/{wr:>4.0f}/{pf(rets):>5.2f}"
        print(row)
    print("\nВалидация: столбец @0.5 сверить с S1-матрицей (543 сделки, BCH-long PF 2.02, AAVE-short 1.74).")


if __name__ == "__main__":
    main()
