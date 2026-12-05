"""Разложение падения AUC «предсказание → сделка» на механизмы (smoke spw=1.0, 2025).

Цепочка населений, на каждом шаге — AUC той же модели:
  A0  все паттерн-бары, метка 'tp'                      (весь сигнал)
  A1  паттерн-бары с P(tp) > порога                     (+ обрезание диапазона порогом)
  A2  бары фактического входа, метка 'tp'               (+ занятость позиции)
  A3  бары входа, исход СДЕЛКИ (profit>0)               (+ смена определения успеха)

Отдельно: контроль корректности сопоставления — предсказание берётся с БАРА СИГНАЛА
(open_date − 1h), а не с бара входа (в sol_cls_auc.py мэтч шёл по open_date напрямую,
то есть на предсказание следующего бара — обе версии приводятся для сравнения).

Плюс материал к вопросу о конструкции метки: money-aligned бинарная метка win=(R>0)
(таймауты с плюсом = выигрыш) — базовые доли, расхождение с 'tp', AUC текущей модели по ней.

Usage (в контейнере): python3 sol_cls_decompose.py
"""
from __future__ import annotations

import glob
import json
import warnings
import zipfile

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import talib.abstract as ta  # noqa: E402

USER = "/freqtrade/user_data"
IDENT = "sol_cls_smoke"
TRADES_ZIP = f"{USER}/backtest_results/CLS_sol_cls_smoke_20250101-20260101.zip"
THR = 0.30
SL_M, TP_M, H = 1.5, 3.0, 24
RR = TP_M / SL_M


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


def build_labels(df: pd.DataFrame, gl: np.ndarray, gs: np.ndarray) -> tuple:
    """reg (частичный R), bin ('tp'=1), cat ('tp'/'sl'/'to') — по конструкции движка."""
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    atr = ta.ATR(df, timeperiod=14).to_numpy(float)
    n = len(df)
    reg = np.full(n, np.nan)
    binr = np.full(n, np.nan)
    cat = np.full(n, "", dtype=object)
    for t in range(n - H):
        if not (gl[t] or gs[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_M * a
        hi, lo = high[t + 1: t + H + 1], low[t + 1: t + H + 1]
        if gl[t]:
            tp_h, sl_h = hi >= entry + TP_M * a, lo <= entry - risk
            end_r = (close[t + H] - entry) / risk
        else:
            tp_h, sl_h = lo <= entry - TP_M * a, hi >= entry + risk
            end_r = (entry - close[t + H]) / risk
        tp_i = int(np.argmax(tp_h)) if tp_h.any() else H + 1
        sl_i = int(np.argmax(sl_h)) if sl_h.any() else H + 1
        if tp_i < sl_i:
            reg[t], binr[t], cat[t] = RR, 1.0, "tp"
        elif sl_i <= tp_i and sl_i <= H:
            reg[t], binr[t], cat[t] = -1.0, 0.0, "sl"
        else:
            reg[t], binr[t], cat[t] = float(np.clip(end_r, -1.0, RR)), 0.0, "to"
    return reg, binr, cat


def auc_of(p: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], y[m]
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main() -> None:
    df = pd.read_feather(
        f"{USER}/data/binance/futures/SOL_USDT_USDT-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()

    _gl, _gs = ichimoku_gates(df)
    gl, gs = _gl.fillna(False).to_numpy(bool), _gs.fillna(False).to_numpy(bool)
    reg, binr, cat = build_labels(df, gl, gs)
    lab = pd.DataFrame({"reg": reg, "bin": binr, "cat": cat, "pat": gl | gs},
                       index=df.index)

    files = sorted(glob.glob(f"{USER}/models/{IDENT}/backtesting_predictions/*.feather"))
    pred = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"], utc=True)
    m = pred.set_index("date")[["tp", "do_predict"]].join(lab, how="inner")
    m = m[m["pat"] & np.isfinite(m["bin"])]
    p, y = m["tp"].to_numpy(float), m["bin"].to_numpy(float)

    print(f"паттерн-баров 2025: {len(m)}, доля 'tp' {100 * y.mean():.1f}%")
    print(f"исходы метки: {pd.Series(m['cat']).value_counts().to_dict()}")
    to_mask = m["cat"].to_numpy() == "to"
    to_pos = (m["reg"].to_numpy() > 0) & to_mask
    print(f"таймауты: {int(to_mask.sum())} ({100 * to_mask.mean():.1f}%), "
          f"из них с R>0: {int(to_pos.sum())} "
          f"({100 * to_pos.sum() / max(to_mask.sum(), 1):.1f}%)")

    print(f"\nA0  AUC все паттерн-бары        = {auc_of(p, y):.3f}  (n={len(y)})")
    sel = p > THR
    print(f"A1  AUC при P>{THR} (порог)       = {auc_of(p[sel], y[sel]):.3f}  "
          f"(n={int(sel.sum())}, доля 'tp' {100 * y[sel].mean():.1f}%)")

    # сделки
    with zipfile.ZipFile(TRADES_ZIP) as z:
        name = [n for n in z.namelist() if n.endswith(".json")
                and "config" not in n and "market_change" not in n][0]
        d = json.loads(z.read(name))
    trades = pd.DataFrame(d["strategy"][list(d["strategy"].keys())[0]]["trades"])
    trades["open_date"] = pd.to_datetime(trades["open_date"], utc=True)
    trades["signal_date"] = trades["open_date"] - pd.Timedelta(hours=1)
    trades["win"] = (trades["profit_ratio"] > 0).astype(float)

    tm = trades.set_index("signal_date").join(m[["tp", "bin", "cat"]],
                                              how="left", rsuffix="_lab")
    matched = tm["tp"].notna()
    print(f"\nсделок {len(trades)}, сматчено на бар СИГНАЛА: {int(matched.sum())}")
    tmm = tm[matched]
    ps = tmm["tp"].to_numpy(float)
    print(f"A2  AUC вход, метка 'tp'        = {auc_of(ps, tmm['bin'].to_numpy(float)):.3f}  "
          f"(доля 'tp' на входах {100 * np.nanmean(tmm['bin']):.1f}%)")
    print(f"A3  AUC вход, исход сделки      = {auc_of(ps, tmm['win'].to_numpy(float)):.3f}  "
          f"(WR {100 * tmm['win'].mean():.1f}%)")

    # старый мэтч по open_date (предсказание следующего бара) — для сверки с 0.511
    tm2 = trades.set_index("open_date").join(m[["tp"]], how="left", rsuffix="_lab")
    p2 = tm2["tp"].to_numpy(float)
    print(f"A3' AUC вход (мэтч по open_date, бар t+1) = "
          f"{auc_of(p2, tm2['win'].to_numpy(float)):.3f}")

    # расхождение метки и сделки
    both = tmm.dropna(subset=["bin"])
    agree = (both["bin"] == both["win"]).mean()
    print(f"\nсовпадение 'tp'-метки и исхода сделки: {100 * agree:.1f}% "
          f"(метка 'no' но сделка в плюсе: "
          f"{int(((both['bin'] == 0) & (both['win'] == 1)).sum())}; "
          f"метка 'tp' но сделка в минусе: "
          f"{int(((both['bin'] == 1) & (both['win'] == 0)).sum())})")

    # money-aligned бинарная метка: win = R>0 (таймауты с плюсом = выигрыш)
    y_money = (m["reg"].to_numpy(float) > 0).astype(float)
    print(f"\nmoney-метка win=(R>0): доля {100 * y_money.mean():.1f}% "
          f"(vs 'tp' {100 * y.mean():.1f}%), расхождение меток на "
          f"{100 * (y_money != y).mean():.1f}% баров")
    print(f"AUC текущей модели по money-метке (все паттерн-бары) = "
          f"{auc_of(p, y_money):.3f}")


if __name__ == "__main__":
    main()
