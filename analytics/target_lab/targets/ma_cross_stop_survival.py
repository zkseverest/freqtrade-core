"""
T43 — Выживаемость стопа после пересечения: «дойдёт ли цена до стопа».

Запрос пользователя (2026-08-10): вынести MAE в отдельный таргет — предсказывать не исход
сделки целиком, а один конкретный вопрос: **не достигнет ли цена стопа**.

Почему это отдельная и, возможно, более лёгкая задача, чем T40:
исход сделки = совместное событие «дошли до тейка И не дошли до стопа». T43 отвечает только
на вторую половину. В проекте безнаковые excursion/MAE-метки переносятся на OOS лучше
знаковых (ETH_Solo: excursion_atr — единственный path-класс с IS≈OOS; ZEC Z-14: MAE-таргет
дал 76.9% переноса отобранных признаков против меты). Направление здесь уже снято крестом,
поэтому MAE считается ПО НАПРАВЛЕНИЮ сделки, а не абстрактно вниз.

Режимы (`mode`):
  `margin` ⭐ — запас до стопа в ATR: (sl_mult×ATR − MAE) / ATR.
                >0 — стоп не задет, величина = насколько с запасом; <0 — задет и насколько глубоко.
                Непрерывный, для регрессии.
  `binary`     — 1.0 если стоп НЕ задет за horizon, иначе 0.0. Для классификатора
                 (в стратегии метки обязаны быть СТРОКОВЫМИ — правило ошибки #35).
  `mae`        — сырой MAE в ATR по направлению сделки (≥0), без привязки к уровню стопа.

Вне баров пересечения метка = 0.0 (запрет #24). Хвост без полного окна → NaN.
Lookahead: только shift(-N) внутри горизонта.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.signals._ma_cross_core import atr as _atr, cross_dir, primary_params  # noqa: E402

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    sl_mult: float = 1.5,
    mode: str = "margin",
    clip: float = 6.0,
    short: int | None = None,
    long: int | None = None,
    kind: str | None = None,
    tp_mult: float = 3.0,
) -> pd.Series:
    """Запас до стопа / факт выживания / MAE — по направлению, заданному крестом.

    short/long/kind — крест метки; по умолчанию PRIMARY. Задавать обязательно, если маска
    отбора считается по другому кресту (иначе метка и маска разъезжаются): та же логика,
    что в `ma_cross_outcome._cross_params`.

    Режим `sl_first` (17.09.2026, §29.5 линии 2h): 1.0, если стоп задет РАНЬШЕ тейка за horizon,
    иначе 0.0 (тейк первым или выход по времени) — бит-в-бит метка головы `sl` движка
    `MACrossFreqAI_2h._build_heads` (вход open[t+1], барьеры sl_mult/tp_mult × ATR[t], первое
    касание по индексу бара). Нужен `tp_mult`. Отбор признаков под голову ведётся на ЭТОЙ метке;
    `margin`/`binary` тейк не учитывают и с головой не совпадают.
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index, name="ma_cross_stop_survival")

    _sp, _lp, _kd = primary_params()
    sp, lp, kind = int(short or _sp), int(long or _lp), str(kind or _kd)
    op = df["open"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    cdir = cross_dir(df, sp, lp, kind).to_numpy(float)

    lab = np.zeros(n, dtype=float)
    for t in range(n - horizon - 1):
        d = cdir[t]
        if d == 0.0:
            continue
        atr_t, entry = a[t], op[t + 1]
        if not np.isfinite(atr_t) or atr_t <= 0 or not np.isfinite(entry):
            lab[t] = np.nan
            continue
        if mode == "sl_first":
            hh = high[t + 1: t + 1 + horizon]
            ll = low[t + 1: t + 1 + horizon]
            if d > 0:
                tp_hits, sl_hits = hh >= entry + tp_mult * atr_t, ll <= entry - sl_mult * atr_t
            else:
                tp_hits, sl_hits = ll <= entry - tp_mult * atr_t, hh >= entry + sl_mult * atr_t
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon + 1
            lab[t] = 1.0 if (sl_i <= horizon and not tp_i < sl_i) else 0.0
            continue
        if d > 0:
            mae = (entry - low[t + 1: t + 1 + horizon].min()) / atr_t
        else:
            mae = (high[t + 1: t + 1 + horizon].max() - entry) / atr_t
        mae = max(mae, 0.0)
        if mode == "mae":
            lab[t] = mae
        elif mode == "binary":
            lab[t] = 1.0 if mae < sl_mult else 0.0
        else:  # margin
            lab[t] = sl_mult - mae
    lab[max(0, n - horizon - 1):] = np.nan
    name = f"ma_cross_stopsurv_{mode}_h{horizon}"
    return pd.Series(lab, index=df.index, name=name).clip(-clip, clip)


def reference_feature(df: pd.DataFrame, horizon: int = 24, **kwargs) -> pd.Series:
    """
    Past-only якорь: недавняя реализованная волатильность ÷ ATR.

    MAE — величинная метка и по природе тянется за волатильностью. Если модель не бьёт этот
    якорь, она предсказывает уровень волы, а не выживаемость конкретного сетапа: для гейта
    входа такой сигнал бесполезен (класс ANCHOR по screen_v2).
    """
    ret = df["close"].pct_change()
    rv = ret.rolling(horizon).std() * np.sqrt(horizon) * df["close"]
    return (rv / _atr(df)).clip(0, 10).rename("ref_realized_vol_atr")
