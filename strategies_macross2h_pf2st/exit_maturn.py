"""
Выход по слому быстрой EMA после достижения доли тейка (задание пользователя 25.09.2026, ZEC 2h).

Механизм: когда лучший ход сделки по ЗАКРЫТЫМ барам достиг `act` × тейка (tp_mult·ATR входа),
правило взведено; на первом закрытом баре, где быстрая EMA (`ema_short`) пошла против позиции
с наклоном не мельче `th_after` ATR/бар и средний наклон EMA за `k_before` баров перед началом
этой «ноги вниз» лежит в [`before_min`, `before_max`), — выход по открытию следующей свечи.

Режимы (`mode`):
  "add"  — дополнительный выход: родной тейк остаётся, правило может закрыть раньше тейка;
  "solo" — единственный выход по прибыли: тейк снят (стоп и тайм-барьер остаются).
           `act` ≥ 99 — контроль «тейк снят, правила нет» (сделка живёт до стопа/тайм-барьера).

Ключи — секция `macross.maturn` конфига; без секции (или `mode` пустой) правило выключено,
поведение движков бит-в-бит прежнее.

⚠️ Заглядывание: в бэктесте с `--timeframe-detail` датафрейм ТФ стратегии содержит ТЕКУЩУЮ
(незакрытую) свечу, и на детальной свече T+1h фильтр `date < current_time` пропускает бар T.
Поэтому закрытыми считаются только бары с `date ≤ current_time − ТФ`.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from pandas import DataFrame


def cfg_maturn(config: dict) -> dict:
    """Нормализованная секция `macross.maturn`; пустой словарь — правило выключено."""
    c = ((config or {}).get("macross", {}) or {}).get("maturn", {}) or {}
    mode = str(c.get("mode", "") or "")
    if mode not in ("", "add", "solo"):
        raise ValueError(f"macross.maturn.mode: ожидается add|solo, получено {mode!r}")
    if not mode:
        return {}
    return dict(
        mode=mode,
        act=float(c.get("act", 0.9)),
        th_after=float(c.get("th_after", 0.0)),
        before_min=None if c.get("before_min") is None else float(c["before_min"]),
        before_max=None if c.get("before_max") is None else float(c["before_max"]),
        k_before=int(c.get("k_before", 3)),
    )


def tp_disabled(cfg: dict) -> bool:
    """True — родной тейк снят (режим solo)."""
    return bool(cfg) and cfg["mode"] == "solo"


def maturn_signal(df: DataFrame, open_date: datetime, current_time: datetime, is_short: bool,
                  base: float, a: float, tp_mult: float, tf_sec: int, cfg: dict) -> Optional[str]:
    """Тег выхода «maturn», если правило сработало на последнем ЗАКРЫТОМ баре, иначе None.

    df — анализированный датафрейм ТФ стратегии (нужны date/high/low/ema_short);
    base — цена первого входа; a — ATR сигнального бара; tp_mult — тейк в ATR."""
    if not cfg or cfg["act"] >= 99 or df is None or df.empty or a is None or a <= 0:
        return None
    hist = df[df["date"] <= current_time - timedelta(seconds=tf_sec)]
    closed = hist[hist["date"] >= open_date]
    if closed.empty or len(hist) < 2:
        return None
    d = -1.0 if is_short else 1.0
    ext = float(closed["low"].min() if is_short else closed["high"].max())
    if (ext - base) * d / a < cfg["act"] * tp_mult:
        return None                                   # взвода нет
    g = d * np.diff(hist["ema_short"].to_numpy(dtype=float)) / a
    gi = float(g[-1])
    if math.isnan(gi) or not (gi < 0 and gi <= -cfg["th_after"]):
        return None                                   # EMA не развернулась (или слом мельче порога)
    if cfg["before_min"] is not None or cfg["before_max"] is not None:
        j = len(g) - 1
        while j - 1 >= 0 and g[j - 1] < 0:
            j -= 1                                    # начало текущей «ноги вниз»
        lo = max(0, j - cfg["k_before"])
        if j <= lo:
            return None
        sb = float(np.nanmean(g[lo:j]))
        if cfg["before_min"] is not None and not sb >= cfg["before_min"]:
            return None
        if cfg["before_max"] is not None and not sb < cfg["before_max"]:
            return None
    return "maturn"
