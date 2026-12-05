"""AUC мета-классификатора P(tp) на ВСЕХ паттерн-барах (не только на входах).

AUC по сделкам (sol_cls_auc.py) меряет модель на выборке, уже сжатой порогом и занятостью
позиции. Здесь метка воспроизводится офлайн ровно по конструкции `_meta_class_labels`
движка (binary): направление — ичимоку-гейт из analytics.signals (единая точка истины),
вне паттерна — знак наклона EMA20 за 3 бара; барьеры метки sl 1.5×ATR / tp 3.0×ATR,
окно 24 бара; 'tp' = TP-барьер раньше SL.

Отвечает на вопрос «есть ли сигнал» независимо от порога и от правил исполнения.

Usage: python3 sol_cls_auc_full.py <identifier> [<identifier> ...]
"""
from __future__ import annotations

import glob
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

USER = "/freqtrade/user_data"
MODELS = f"{USER}/models"
SL_M, TP_M, H = 1.5, 3.0, 24


def wilder_atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def ichimoku_gates(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Гейт Ишимоку 1:1 с `IchimokuSOL._ichimoku_gates` (та же формула, что в
    analytics/signals/ichimoku_{long,short}.py — единая точка истины паттерна)."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
    cloud_bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
    gate_long = (c > cloud_top) & (tenkan > kijun) & (c > c.shift(26))
    gate_short = (c < cloud_bot) & (tenkan < kijun) & (c < c.shift(26))
    return gate_long, gate_short


def build_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Обе бинарные меты и маска паттерн-баров — как в движке.

    y_tp    — 1 = 'tp' (TP-барьер первым);      meta_class_mode="binary"
    y_money — 1 = 'win' (итог сетапа R>0);      meta_class_mode="money"
    Различаются только на таймаутах: с R>0 они у money уходят в успех.
    """
    close, high, low = (df[c].to_numpy(float) for c in ("close", "high", "low"))
    atr = wilder_atr(df["high"], df["low"], df["close"]).to_numpy()
    _gl, _gs = ichimoku_gates(df)
    gl, gs = _gl.fillna(False).to_numpy(bool), _gs.fillna(False).to_numpy(bool)
    ema20 = df["close"].ewm(span=20, adjust=False).mean()
    ema_dir = np.where(ema20.diff(3).fillna(0.0).to_numpy() >= 0, 1.0, -1.0)

    n = len(df)
    y_tp, y_money = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n - H):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            y_tp[t] = y_money[t] = 0.0
            continue
        is_long = gl[t] if (gl[t] or gs[t]) else (ema_dir[t] > 0)
        entry, risk = close[t], SL_M * a
        hi, lo = high[t + 1: t + H + 1], low[t + 1: t + H + 1]
        if is_long:
            tp_hits, sl_hits = hi >= entry + TP_M * a, lo <= entry - risk
            end_r = (close[t + H] - entry) / risk
        else:
            tp_hits, sl_hits = lo <= entry - TP_M * a, hi >= entry + risk
            end_r = (entry - close[t + H]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
        is_tp = tp_i < sl_i and tp_i <= H
        y_tp[t] = 1.0 if is_tp else 0.0
        if is_tp:
            y_money[t] = 1.0
        elif sl_i <= tp_i and sl_i <= H:
            y_money[t] = 0.0
        else:
            y_money[t] = 1.0 if end_r > 0 else 0.0
    return y_tp, y_money, (gl | gs)


def auc_of(p: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main() -> None:
    df = pd.read_feather(
        f"{USER}/data/binance/futures/SOL_USDT_USDT-1h-futures.feather")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    y_tp, y_money, pat = build_labels(df)
    lab = pd.DataFrame({"y_tp": y_tp, "y_money": y_money, "pat": pat}, index=df.index)

    for ident in sys.argv[1:]:
        files = sorted(glob.glob(f"{MODELS}/{ident}/backtesting_predictions/*.feather"))
        if not files:
            print(f"{ident}: дампов нет")
            continue
        pred = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
        pred["date"] = pd.to_datetime(pred["date"], utc=True)
        # имя колонки вероятности = имя позитивного класса ('tp' для binary, 'win' для money)
        pcol = "win" if "win" in pred.columns else "tp"
        m = pred.set_index("date").join(lab, how="inner").dropna(subset=["y_tp", pcol])
        p = m[pcol].to_numpy(float)
        pm = m["pat"].to_numpy(bool)
        print(f"\n=== {ident} === баров={len(m)}  колонка P: '{pcol}'  "
              f"паттерн-баров={100 * pm.mean():.1f}%")
        # AUC по ОБЕИМ меткам: своей и чужой — видно, что именно ранжирует модель
        for tag, y in (("tp   ", m["y_tp"].to_numpy(float)),
                       ("money", m["y_money"].to_numpy(float))):
            base = 100 * y[pm].mean() if pm.sum() else float("nan")
            print(f"  AUC по метке {tag}: все бары {auc_of(p, y):.3f} | "
                  f"паттерн-бары {auc_of(p[pm], y[pm]):.3f}  (база {base:.1f}%)")
        # монотонность: факт-доля успеха по квинтилям вероятности (метка модели)
        y_own = m["y_money"].to_numpy(float) if pcol == "win" else m["y_tp"].to_numpy(float)
        if pm.sum() > 50:
            q = pd.qcut(p[pm], 5, duplicates="drop", labels=False)
            wr = [100.0 * y_own[pm][q == i].mean() for i in sorted(set(q))]
            print(f"  факт-доля успеха по квинтилям P({pcol}): "
                  + " → ".join(f"{v:.1f}%" for v in wr))


if __name__ == "__main__":
    main()
