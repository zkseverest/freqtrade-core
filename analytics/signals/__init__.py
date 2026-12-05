"""
Общая библиотека сигнальных масок для Target Lab, Feature Lab и FreqAI стратегий.

Каждый файл в этой папке = одно определение сигнала (паттерн / событие / условие).
Файл содержит функцию compute(df) → pd.Series[bool], которая возвращает True
на тех барах, где сигнал активен (например, где сработал PPR).

Эта же библиотека импортируется в стратегиях при их написании — никакого
дублирования логики между лабораториями и боевой стратегией.

Подробности — см. README.md в этой папке.
"""
import importlib
import pandas as pd


def load_signal(name: str):
    """
    Загружает модуль сигнала по короткому имени.

    Примеры:
      load_signal("ppr_long")            → модуль ppr_long.py
      load_signal("signals.ppr_long")    → то же самое
      load_signal("analytics.signals.ppr_long") → то же самое

    Возвращает модуль с функцией compute(df).
    """
    # Нормализуем имя — убираем префиксы, оставляем только последнюю часть
    short = name.split(".")[-1]
    # При запуске из analytics/ пакет доступен как "signals", не "analytics.signals"
    try:
        return importlib.import_module(f"signals.{short}")
    except ModuleNotFoundError:
        return importlib.import_module(f"analytics.signals.{short}")


def resolve_mask(spec, df: pd.DataFrame) -> pd.Series:
    """
    Универсальный резолвер маски из конфига Target Lab / Feature Lab.

    spec может быть:
      - строка-модуль: "ppr_long" или "signals.ppr_long"
        → импортирует модуль и зовёт его compute(df)
      - строка-выражение: "(close > high.shift(1)) & (low.shift(1) < low.shift(2))"
        → выполняет через df.eval()
      - None: возвращает маску из всех True (без фильтрации)

    Возвращает pd.Series[bool] с тем же индексом что и df.
    """
    if spec is None:
        return pd.Series(True, index=df.index)

    s = str(spec).strip()

    # Эвристика: если строка содержит операторы / скобки / точки внутри выражения —
    # это inline expression. Иначе — имя модуля.
    looks_like_expr = any(ch in s for ch in ["(", ")", "&", "|", "<", ">", "=", "+", "-"])
    if looks_like_expr:
        try:
            mask = df.eval(s)
        except Exception as e:
            raise ValueError(f"Не удалось вычислить mask-выражение '{s}': {e}")
    else:
        try:
            mod = load_signal(s)
        except ModuleNotFoundError as e:
            raise ValueError(
                f"Не найден модуль сигнала '{s}'. "
                f"Создай файл analytics/signals/{s.split('.')[-1]}.py с функцией compute(df). "
                f"Оригинал: {e}"
            )
        if not hasattr(mod, "compute"):
            raise ValueError(f"Модуль {s} не содержит функцию compute(df)")
        mask = mod.compute(df)

    return mask.fillna(False).astype(bool)
