"""
Пересечение EMA8/EMA34 — маска для пар ветки MACross-2H (создана 05.09.2026).

Назначение: пар-специфичный отбор признаков на 2h. Крест 8/34 оказался лучшим у 20 из 32
пар при переотборе версий в режиме «одна позиция» (журнал §10, `one_map_best.csv`), но
маски под него в `signals/` не было — были только 5/20, 10/50, 20/100.

⚠️ Маска обязана совпадать с крестом метки и движка: `ma_cross_any` читает `PRIMARY` (10/50),
и при кресте пары 8/34 маска отбирала бы бары другого паттерна, чем метка (ловушка
Итерации 0 фабрики XLM: на маске оставалось ~2 % ненулевых меток).

Параметры явные, от `PRIMARY` не зависят.
"""
import pandas as pd

from ._ma_cross_core import cross_dir, cross_mask

KIND, SHORT_P, LONG_P = "ema", 8, 34


def compute(df: pd.DataFrame) -> pd.Series:
    """True на баре пересечения EMA8 × EMA34 (любое направление)."""
    return cross_mask(df, SHORT_P, LONG_P, KIND)


def direction(df: pd.DataFrame) -> pd.Series:
    """Знак сделки: +1 лонг / −1 шорт / 0 нет сигнала."""
    return cross_dir(df, SHORT_P, LONG_P, KIND)
