"""
T32 — Мета-исход сетапа Ишимоку (meta-labeling, барьерный first-hit в R-единицах).

Гипотеза: не предсказывать рынок, а предсказывать ИСХОД собственной сделки на баре, где
активен Ишимоку-гейт. Для каждого паттерн-бара симулируется сделка: вход close[t],
SL = ∓sl_mult×ATR14[t], TP = ±tp_mult×ATR14[t], окно horizon баров вперёд.
Метка: +rr R при TP-first (rr = tp_mult/sl_mult), −1R при SL-first (одновременное касание в
одном баре → консервативно SL), при таймауте — частичный R по close конца окна, клип [−1, rr].
Вне паттерна → 0.0 (метка определена ВЕЗДЕ, без NaN-маски — правило #24; в лабораториях
анализ ограничивается mask: ichimoku_any, в стратегии баланс через sample_weight × N).

Источник истины паттерна — analytics/signals/ichimoku_long|short.py (НЕ дублируется здесь).
Порт 1:1 с `IchimokuFreqAI_4h_ETH._meta_outcome_label` — лаборатория и прод считают одно и то же.

Режимы `mode` (17.09.2026, правило #47 — все метки движков Ишимоку, которых не было в лаборатории):
  "r"           (дефолт, прежнее поведение бит-в-бит) — исход в R, только гейт-бары;
  "binary"      — `_meta_binary_label` (ETH, Этап 25): 1.0 = тейк первым, 0.0 = стоп/таймаут, только гейт-бары;
  "cls_tp"      — класс 'tp' метки `_meta_class_labels` (ETH/ZEC/SOL, режимы m3 и binary): 1.0/0.0;
  "cls_sl"      — класс 'sl' (m3); "cls_timeout" — класс 'timeout' (m3);
  "money_win"   — класс 'win' режима money (SOL Э6): тейк первым ИЛИ таймаут с R > 0.
  Классовые режимы определены на ВСЕХ барах: сторона = Ишимоку-гейт, вне гейта — знак EMA20.diff(3)
  (как в движках); при ATR ≤ 0 — класс «неуспеха» (timeout / no / loss), т.е. 0.0 (cls_timeout → 1.0).
Параметры движков: `side_mode` (both | long_only | short_only — исключённая сторона «вне паттерна»),
`relax` (none | cloud | tk | chikou — Этап 24 ETH, снимает одно условие гейта). Барьеры метки SOL/ZEC
(`label_sl_atr_mult` / `label_tp_atr_mult`) передаются как sl_mult / tp_mult.
ATR14 и EMA20 — pandas_ta (в контейнере freqtrade использует TA-Lib → бит-в-бит с движками).

Lookahead: только shift(-N) внутри окна (задача таргета). Хвост без полного окна → NaN.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pandas_ta as ta

sys.path.insert(0, "/home/dev/trade")
from analytics.signals import ichimoku_long, ichimoku_short  # noqa: E402

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"

ATR_PERIOD = 14
MODES = ("r", "binary", "cls_tp", "cls_sl", "cls_timeout", "money_win")


def gates(df: pd.DataFrame, relax: str = "none", side_mode: str = "both") -> tuple[np.ndarray, np.ndarray]:
    """Гейт Ишимоку (long, short) как в движках: `_ichimoku_gates(relax)` + маска `side_mode`."""
    if relax == "none":
        gl = ichimoku_long.compute(df).fillna(False)
        gs = ichimoku_short.compute(df).fillna(False)
    else:
        h, l, c = df["high"], df["low"], df["close"]
        tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
        kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
        top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
        bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
        t = pd.Series(True, index=df.index)
        cl_l, cl_s = (t, t) if relax == "cloud" else (c > top, c < bot)
        tk_l, tk_s = (t, t) if relax == "tk" else (tenkan > kijun, tenkan < kijun)
        ch_l, ch_s = (t, t) if relax == "chikou" else (c > c.shift(26), c < c.shift(26))
        gl, gs = (cl_l & tk_l & ch_l).fillna(False), (cl_s & tk_s & ch_s).fillna(False)
    gl, gs = gl.to_numpy(bool), gs.to_numpy(bool)
    if side_mode == "long_only":
        gs = np.zeros_like(gs)
    elif side_mode == "short_only":
        gl = np.zeros_like(gl)
    return gl, gs


def atr14(df: pd.DataFrame) -> np.ndarray:
    return ta.atr(df["high"], df["low"], df["close"], length=ATR_PERIOD).to_numpy(float)


def ema_dir(df: pd.DataFrame) -> np.ndarray:
    """Сторона вне гейта в движках: знак EMA20.diff(3) (≥ 0 → лонг)."""
    ema20 = ta.ema(df["close"], length=20)
    return np.where(ema20.diff(3).fillna(0.0).to_numpy() >= 0, 1.0, -1.0)


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    sl_mult: float = 1.5,
    tp_mult: float = 3.0,
    mode: str = "r",
    side_mode: str = "both",
    relax: str = "none",
) -> pd.Series:
    """Барьерный исход сетапа Ишимоку (см. режимы в шапке). Хвост без окна — NaN."""
    if mode not in MODES:
        raise ValueError(f"ichimoku_meta_outcome: неизвестный mode {mode!r}")
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr14(df)
    gl, gs = gates(df, relax=relax, side_mode=side_mode)
    rr = tp_mult / sl_mult
    classes = mode.startswith("cls_") or mode == "money_win"
    edir = ema_dir(df) if classes else None

    lab = np.zeros(n, dtype=float)
    for t in range(n - horizon):
        on_gate = gl[t] or gs[t]
        if not on_gate and not classes:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            lab[t] = (1.0 if mode == "cls_timeout" else 0.0) if classes else np.nan
            continue
        is_long = gl[t] if on_gate else (edir[t] > 0)
        entry, risk = close[t], sl_mult * a
        hi = high[t + 1: t + horizon + 1]
        lo = low[t + 1: t + horizon + 1]
        if is_long:
            tp_hits = hi >= entry + tp_mult * a
            sl_hits = lo <= entry - risk
            end_r = (close[t + horizon] - entry) / risk
        else:
            tp_hits = lo <= entry - tp_mult * a
            sl_hits = hi >= entry + risk
            end_r = (entry - close[t + horizon]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon + 1
        is_tp = tp_i < sl_i and tp_i <= horizon
        is_sl = (not is_tp) and sl_i <= tp_i and sl_i <= horizon
        if mode == "r":
            lab[t] = rr if tp_i < sl_i else (-1.0 if (sl_i <= tp_i and sl_i <= horizon)
                                              else float(np.clip(end_r, -1.0, rr)))
        elif mode == "binary":
            lab[t] = 1.0 if tp_i < sl_i else 0.0
        elif mode == "cls_tp":
            lab[t] = 1.0 if is_tp else 0.0
        elif mode == "cls_sl":
            lab[t] = 1.0 if is_sl else 0.0
        elif mode == "cls_timeout":
            lab[t] = 1.0 if not (is_tp or is_sl) else 0.0
        else:  # money_win
            lab[t] = 1.0 if (is_tp or (not is_sl and end_r > 0)) else 0.0
    lab[n - horizon:] = np.nan
    suffix = "" if mode == "r" else f"_{mode}"
    return pd.Series(lab, index=df.index, name=f"ichi_meta{suffix}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    **kwargs,
) -> pd.Series:
    """Наивный past-only прокси для тавтология-теста: прошлый ход ÷ ATR (моментум сетапа).

    НЕ использует будущее. Если модель ≈ этот якорь — метка геометрична, ML не нужен.
    """
    atr = ta.atr(df["high"], df["low"], df["close"], length=ATR_PERIOD)
    past_ret = df["close"] - df["close"].shift(horizon)
    return (past_ret / (atr + 1e-9)).clip(-10, 10).rename("ref_past_ret_atr")
