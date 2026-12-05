"""
T40 — Мета-исход сделки по пересечению средних (meta-labeling, барьерный first-hit в R).

Гипотеза: направление даёт ПРАВИЛО (крест средних), ML предсказывает КАЧЕСТВО сигнала —
«выстрелит ли этот конкретный крест». Задача качества по построению ближе к безнаковым
меткам, а они в проекте переносятся на OOS (в отличие от прямого предсказания направления,
закрытого 5 независимыми подтверждениями — см. RESEARCH_INDEX).

Симуляция сделки на каждом баре пересечения:
  вход      = open[t+1]                   (сигнал известен на закрытии t → исполнение на t+1)
  риск R    = sl_mult × ATR14[t]
  SL/TP     = вход ∓ sl_mult×ATR, вход ± tp_mult×ATR (зеркально для шорта)
  окно      = horizon баров после входа
  метка     = +rr при TP-first (rr = tp_mult/sl_mult), −1 при SL-first,
              при одновременном касании внутри одного бара — консервативно SL,
              при таймауте — частичный R по close конца окна, клип [−1, rr]

Вне баров пересечения метка = 0.0 (НЕ NaN — запрет #24: NaN-маска в таргете разваливает
обучение FreqAI). Ограничение анализа на сигнальные бары делается через `mask: ma_cross_any`
в лабораториях и через `sample_weight × N` в стратегии.

Отличие от порта `ichimoku_meta_outcome` (осознанное): там вход по close[t], здесь по
open[t+1] — исключает бесплатный гэп между закрытием сигнальной свечи и реальным входом.

Lookahead: только shift(-N) внутри окна сделки. Хвост без полного окна → NaN.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.signals._ma_cross_core import atr as _atr, cross_dir, primary_params  # noqa: E402

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"


def _cross_params(short: int | None = None, long: int | None = None,
                  kind: str | None = None) -> tuple[int, int, str]:
    """
    Параметры креста МЕТКИ: явные аргументы (из `target.params` YAML) перекрывают `PRIMARY`.

    Нужно пер-парным веткам с крестом ≠ PRIMARY (XLM/OP/AVAX = EMA 5/20 при PRIMARY 10/50):
    без этого метка считается по кресту 10/50, а маска — по 5/20, и на маске остаётся
    ~2% ненулевых меток (найдено 2026-08-24, Итерация 0 фабрики XLM). Признаки при этом
    НЕ трогаем — лаб-модули признаков читают PRIMARY так же, как движок стратегии.
    """
    sp, lp, kd = primary_params()
    return int(short or sp), int(long or lp), str(kind or kd)


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    sl_mult: float = 1.5,
    tp_mult: float = 3.0,
    cost_frac: float = 0.0012,
    short: int | None = None,
    long: int | None = None,
    kind: str | None = None,
    mode: str = "r",
) -> pd.Series:
    """
    Барьерный исход сетапа в R-единицах.

    horizon   — временной барьер в барах
    sl_mult   — стоп в ATR14 (он же определяет размер 1R)
    tp_mult   — тейк в ATR14
    cost_frac — суммарные издержки round-trip долей цены (0.0012 = 0.12%)
    short/long/kind — крест метки; по умолчанию PRIMARY (задавать для пар с другим крестом)
    mode      — "r" (по умолчанию, прежнее поведение бит-в-бит): исход в R;
                "tp_first" / "sl_first" (11.09.2026, трек ZEC §27.8): бинарные метки голов
                1:1 с `MACrossFreqAI_2h._build_heads` — 1.0, если тейк задет РАНЬШЕ стопа
                (tp_first) / стоп задет раньше тейка (sl_first) в пределах horizon, иначе 0.0;
                одновременное касание в одном баре → стоп; таймаут → 0.0 у обеих.
                Для отбора признаков под голову на той же метке, на которой она обучается.
                "timeout" (17.09.2026, правило #47): голова `to` движков MACross 2h/4h — 1.0, если за
                horizon не задет ни один барьер, иначе 0.0.
                "tb3" (17.09.2026): тройной барьер сетапа (Лопес де Прадо) одной колонкой — +1 тейк
                первым, −1 стоп первым (одновременное касание → стоп), 0 таймаут; это one-hot голов
                tp/sl/to (вариант D, гейт argmax) в одной метке. ≠ модуль `triple_barrier`
                (тот симметричный ±TP_K×ATR без стопа и без стороны креста).
                "pct" (17.09.2026): `outcome_pct` движка 2h (§27.22) — исход в R × sl_mult × ATR[t] /
                open[t+1] × 100, то есть та же сделка в процентах цены (с издержками).
    """
    if mode not in ("r", "tp_first", "sl_first", "timeout", "tb3", "pct"):
        raise ValueError(f"ma_cross_outcome: неизвестный mode {mode!r}")
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index, name="ma_cross_outcome")

    sp, lp, kind = _cross_params(short, long, kind)
    op = df["open"].to_numpy(float)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    cdir = cross_dir(df, sp, lp, kind).to_numpy(float)
    rr = tp_mult / sl_mult

    lab = np.zeros(n, dtype=float)
    for t in range(n - horizon - 1):
        d = cdir[t]
        if d == 0.0:
            continue
        risk = sl_mult * a[t]
        if not np.isfinite(risk) or risk <= 0:
            lab[t] = np.nan
            continue
        entry = op[t + 1]
        cost_r = cost_frac * entry / risk          # издержки, выраженные в R
        hi = high[t + 1: t + 1 + horizon]
        lo = low[t + 1: t + 1 + horizon]
        if d > 0:
            tp_hits = hi >= entry + tp_mult * a[t]
            sl_hits = lo <= entry - risk
            end_r = (close[t + horizon] - entry) / risk
        else:
            tp_hits = lo <= entry - tp_mult * a[t]
            sl_hits = hi >= entry + risk
            end_r = (entry - close[t + horizon]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon + 1
        if mode == "tp_first":                      # бинарная метка головы «тейк» (как _build_heads)
            lab[t] = 1.0 if tp_i < sl_i else 0.0
            continue
        if mode == "sl_first":                      # бинарная метка головы «стоп»
            lab[t] = 1.0 if (sl_i <= horizon and not tp_i < sl_i) else 0.0
            continue
        if mode == "timeout":                       # бинарная метка головы «таймаут» (`to`)
            lab[t] = 1.0 if (not tp_i < sl_i and not sl_i <= horizon) else 0.0
            continue
        if mode == "tb3":                           # тройной барьер сетапа одной колонкой
            lab[t] = 1.0 if tp_i < sl_i else (-1.0 if sl_i <= horizon else 0.0)
            continue
        if tp_i < sl_i:
            lab[t] = rr - cost_r
        elif sl_i <= horizon:
            lab[t] = -1.0 - cost_r
        else:
            lab[t] = float(np.clip(end_r, -1.0, rr)) - cost_r
        if mode == "pct":                           # та же сделка в % цены (outcome_pct движка 2h)
            lab[t] = lab[t] * risk / entry * 100.0
    lab[max(0, n - horizon - 1):] = np.nan
    suffix = "" if mode == "r" else f"_{mode}"
    return pd.Series(lab, index=df.index, name=f"ma_cross_outcome{suffix}_h{horizon}")


def reference_feature(df: pd.DataFrame, horizon: int = 24, **kwargs) -> pd.Series:
    """
    Past-only якорь для тавтология-теста: расстояние средних ÷ ATR на баре сигнала.

    Это самая очевидная «сила креста», доступная без модели. Если модель ≈ этот якорь —
    метка геометрична и ML не нужен (достаточно правила «крест с расхождением > X»).
    """
    sp, lp, kind = _cross_params(kwargs.get("short"), kwargs.get("long"), kwargs.get("kind"))
    from analytics.signals._ma_cross_core import moving_average, spread  # noqa: F401
    d = spread(df, sp, lp, kind)
    return (d / _atr(df)).clip(-10, 10).rename("ref_ma_dist_atr")
