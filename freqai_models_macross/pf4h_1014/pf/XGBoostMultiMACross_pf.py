"""
XGBoostMultiMACross_pf — класс модели портфельного бота MACross 4h (2026-10-14): головы модели и их признаки
по паре (`macross_pairs[<пара>].freqai`: macross_heads, macross_head_cols, …) поверх общей секции `freqai`.

Надстройка над `XGBoostMultiMACross` (версия bot29, md5 70fe8868): `fit` выполняется в контексте пары
`dk.pair` (thread-local — обучение FreqAI идёт в отдельном потоке), в котором `self.freqai_info` возвращает
секцию `freqai` с ключами этой пары. Без `macross_pairs` — бит-в-бит как базовый класс.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from XGBoostMultiMACross import XGBoostMultiMACross  # noqa: E402

from freqtrade.freqai.data_kitchen import FreqaiDataKitchen  # noqa: E402

_CTX = threading.local()


class XGBoostMultiMACross_pf(XGBoostMultiMACross):
    """XGBoostMultiMACross с пер-парными головами и признаками (см. docstring модуля)."""

    @property
    def freqai_info(self) -> Any:  # type: ignore[override]
        """Секция `freqai`; в контексте пары — с её ключами из `macross_pairs`."""
        base = self.__dict__.get("_fi_global")
        pair = getattr(_CTX, "pair", None)
        if pair is None or not base:
            return base
        pp = ((self.__dict__.get("config") or {}).get("macross_pairs") or {}).get(pair) or {}
        fa = pp.get("freqai")
        return {**base, **fa} if fa else base

    @freqai_info.setter
    def freqai_info(self, value: Any) -> None:
        self.__dict__["_fi_global"] = value

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """Обучение голов пары `dk.pair` с её настройками."""
        prev = getattr(_CTX, "pair", None)
        _CTX.pair = dk.pair
        try:
            return super().fit(data_dictionary, dk, **kwargs)
        finally:
            _CTX.pair = prev
