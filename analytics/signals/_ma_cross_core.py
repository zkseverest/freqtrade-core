"""
Ядро паттерна «пересечение скользящих средних» (MA cross) — параметризованные формулы.

Это НЕ сигнал-модуль (в нём нет `compute(df)` без параметров) — это общая библиотека,
на которую ссылаются тонкие обёртки `ma_cross_*.py`, признаки Feature Lab
(`feature_lab/features/ma_geometry.py`) и таргеты Target Lab (`ma_cross_*.py`).

Единая точка истины: параметры рабочей конфигурации живут в словаре `PRIMARY`.
Смена рабочего конфига линии = правка ТОЛЬКО этого словаря → автоматически меняются
маска, признаки, таргеты и стратегия. Дублировать формулы где-либо ещё запрещено.

Lookahead: используются только текущий и прошлые бары (`.shift(N)`, N ≥ 1).
Пересечение фиксируется на ЗАКРЫТОМ баре: spread сменил знак между t−1 и t.
Вход исполняется на следующем баре — это ответственность стратегии, не маски.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Рабочая конфигурация линии (единая точка истины)
# ─────────────────────────────────────────────────────────────────────────────
PRIMARY: dict[str, object] = {
    "kind": "ema",   # ema | sma | wma
    "short": 10,     # период короткой средней
    "long": 50,      # период длинной средней
}
# ─── Обоснование выбора 10/50 (зафиксировано ДО ML-прогонов, журнал §1) ──────────────
# Требование проектной парадигмы: паттерн должен нести эдж САМ, ML — только мета-фильтр.
# Замер на ETH 4h (2023-02…2026-05), барьеры 1.5/3.0 ATR, h=24, издержки 0.12%:
#   конфиг   событий(всего)  PF по периодам 2023/2024/2025/2026H1
#   5/20        437          0.81 / 0.97 / 0.85 / 0.66   ← событий много, эджа НЕТ
#   10/50       199          1.24 / 1.48 / 1.19 / 0.75   ← эдж есть, событий мало
#   20/100       98          1.77 / 3.43 / 1.02 / 0.61   ← PF красив, но 13–29 сделок = шум
# Выбран 10/50: единственный, где эдж есть И выборка не вырождена. Дефицит событий
# (~55/период на ETH соло) закрывается ПУЛОМ ПАР, а не смягчением требований к паттерну.
# 5/20 остаётся контрольной веткой «ML обязан создать эдж с нуля» (ожидание: не создаст).
# 20/100 исключён сознательно: PF 3.43 на 29 сделках — ровно тот класс чисел, на котором
# проект уже обжигался (traj_short §14). Ревизия — только по матрице M1 (журнал §4).

ATR_PERIOD = 14


def moving_average(series: pd.Series, period: int, kind: str = "ema") -> pd.Series:
    """Скользящая средняя заданного типа. Только прошлые и текущий бары."""
    if kind == "ema":
        return series.ewm(span=period, adjust=False).mean()
    if kind == "sma":
        return series.rolling(period).mean()
    if kind == "wma":
        w = np.arange(1, period + 1, dtype=float)
        return series.rolling(period).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)
    raise ValueError(f"неизвестный тип средней: {kind}")


def atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    """ATR (Wilder-упрощённый, rolling mean по True Range) — общий делитель линии."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean().replace(0, np.nan)


def spread(df: pd.DataFrame, short: int, long: int, kind: str) -> pd.Series:
    """Разность средних MA_short − MA_long в единицах цены."""
    c = df["close"]
    return moving_average(c, short, kind) - moving_average(c, long, kind)


def cross_dir(df: pd.DataFrame, short: int, long: int, kind: str) -> pd.Series:
    """
    Направление пересечения на закрытом баре:
      +1 — короткая пересекла длинную снизу вверх (long-сигнал),
      −1 — сверху вниз (short-сигнал),
       0 — пересечения на этом баре нет.
    """
    d = spread(df, short, long, kind)
    prev = d.shift(1)
    up = (d > 0) & (prev <= 0)
    dn = (d < 0) & (prev >= 0)
    out = pd.Series(0.0, index=df.index)
    out[up] = 1.0
    out[dn] = -1.0
    # первые бары, где средние ещё не определены, не могут быть сигналом
    return out.where(d.notna() & prev.notna(), 0.0)


def cross_mask(df: pd.DataFrame, short: int, long: int, kind: str) -> pd.Series:
    """Булева маска баров, на которых произошло пересечение (любое направление)."""
    return (cross_dir(df, short, long, kind) != 0).fillna(False)


def state_sign(df: pd.DataFrame, short: int, long: int, kind: str) -> pd.Series:
    """Текущее состояние: +1 короткая выше длинной, −1 ниже, 0 неопределено."""
    d = spread(df, short, long, kind)
    return pd.Series(np.sign(d.to_numpy()), index=df.index).fillna(0.0)


def primary_params() -> tuple[int, int, str]:
    """Кортеж (short, long, kind) рабочей конфигурации — для импорта из лабораторий.

    Переопределяется переменной окружения `MA_CROSS_PRIMARY` в формате `<short>/<long>/<kind>`
    (например `8/34/ema`). Введено 05.09.2026 (ветка MACross-2H): модули признаков
    `ma_geometry`, `ma_geometry_ext`, `ma_cross_context` (и их копии `fl_ma_*` в
    `strategies_macross/`) читают крест ТОЛЬКО отсюда, поэтому пар-специфичный отбор
    признаков для пары с крестом ≠ 10/50 считал геометрию по чужому кресту: метка и маска
    по своему (8/34 у DASH/AVAX, 20/100 у ADA), а признаки — по 10/50.

    ⚠️ Переменная влияет на весь процесс — задавать только для запуска лаборатории под
    конкретную пару. Без неё возвращается `PRIMARY` (10/50), то есть боевые стратегии и
    все прежние прогоны работают бит-в-бит как раньше.
    """
    env = os.environ.get("MA_CROSS_PRIMARY", "").strip()
    if env:
        parts = env.split("/")
        if len(parts) != 3:
            raise ValueError(f"MA_CROSS_PRIMARY должен быть вида '8/34/ema', получено: {env!r}")
        return int(parts[0]), int(parts[1]), str(parts[2])
    return int(PRIMARY["short"]), int(PRIMARY["long"]), str(PRIMARY["kind"])
