"""
MACrossFreqAI_4h_pf — портфельный бот MACross 4h: несколько пар в одном боте, у каждой пары свои настройки
каркаса (кресты, стоп/тейк, барьер, выходы runner) и ML-фильтра (гейт, порог, головы модели и их признаки).

Создан 2026-10-14 (решение пользователя: бот 1 = ETH вариант bot25 + XLM bot28 + XRP bot29 вместо трёх ботов).
Тонкая надстройка над `MACrossFreqAI_4h` (версия bot29, md5 d8181ecd) — логика стратегии НЕ меняется:

* пер-парные значения — `macross_pairs[<пара>] = {"macross": {...}, "freqai": {...}}` поверх общих секций
  `macross` / `freqai` конфига (ключ пары выигрывает);
* в каждом вызове, где известна пара (populate_*, признаки и метка FreqAI, custom_stoploss, custom_exit,
  leverage, confirm_trade_entry, custom_stake_amount), включается контекст пары: `self.config` возвращает
  конфиг с секциями этой пары, а параметры, которые базовый класс читает в `bot_start` (sl_mult, tp_mult,
  max_bars, pred_quantile, runner_* …), берутся из значений пары;
* контекст thread-local: FreqAI обучает модели в отдельном потоке и сам вызывает признаки и метку с metadata
  пары — обёртки этих методов включают контекст и там;
* без `macross_pairs` поведение бит-в-бит как у базового класса.

Класс модели — `XGBoostMultiMACross_pf` (головы и их признаки по паре, контекст по `dk.pair`).
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from datetime import datetime
from typing import Any, Iterator, Optional

from pandas import DataFrame

from freqtrade.persistence import Trade

sys.path.insert(0, os.path.dirname(__file__))
from MACrossFreqAI_4h import MACrossFreqAI_4h  # noqa: E402

logger = logging.getLogger(__name__)

# Параметры, которые базовый класс читает из секции `macross` в bot_start (список — как в bot_start версии d8181ecd)
PP_ATTRS: tuple[str, ...] = (
    "sl_mult", "tp_mult", "max_bars", "pred_quantile", "pred_window", "pred_min_events",
    "entry_signal_bars", "no_exit_first_bar", "loss_streak_n", "loss_streak_action",
    "tp_trail_atr", "be12_bars", "be12_min_peak_atr", "runner_cap_bars", "runner_mode", "runner_trail_atr",
)

_CTX = threading.local()


def current_pair() -> Optional[str]:
    """Пара текущего контекста потока (None — вне контекста)."""
    return getattr(_CTX, "pair", None)


@contextlib.contextmanager
def use_pair(pair: Optional[str]) -> Iterator[None]:
    """Включить контекст пары на время вызова (вложенные вызовы восстанавливают прежний)."""
    prev = getattr(_CTX, "pair", None)
    _CTX.pair = pair
    try:
        yield
    finally:
        _CTX.pair = prev


def merged_config(cfg: Optional[dict], pair: Optional[str]) -> Optional[dict]:
    """Конфиг, в котором секции `macross` / `freqai` дополнены значениями пары из `macross_pairs`."""
    if not cfg or not pair:
        return cfg
    pp = (cfg.get("macross_pairs") or {}).get(pair)
    if not pp:
        return cfg
    out = dict(cfg)
    for sec in ("macross", "freqai"):
        if pp.get(sec):
            out[sec] = {**(cfg.get(sec) or {}), **pp[sec]}
    return out


class _PairAttr:
    """Атрибут с пер-парным значением.

    Чтение в контексте пары → значение пары (если задано), иначе общее; общее не задано → атрибут класса.
    Запись: во время пер-парного прохода bot_start (флаг `_pp_collect`) — значение пары, иначе — общее.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return getattr(MACrossFreqAI_4h, self.name)
        d = obj.__dict__
        pair = current_pair()
        if pair is not None:
            per = d.get("_pp_vals", {}).get(pair)
            if per is not None and self.name in per:
                return per[self.name]
        glob = d.get("_pp_global", {})
        if self.name in glob:
            return glob[self.name]
        return getattr(MACrossFreqAI_4h, self.name)

    def __set__(self, obj: Any, value: Any) -> None:
        d = obj.__dict__
        pair = current_pair()
        if pair is not None and d.get("_pp_collect"):
            d.setdefault("_pp_vals", {}).setdefault(pair, {})[self.name] = value
        else:
            d.setdefault("_pp_global", {})[self.name] = value


class MACrossFreqAI_4h_pf(MACrossFreqAI_4h):
    """Портфельная версия MACrossFreqAI_4h: настройки по паре через `macross_pairs` (см. docstring модуля)."""

    # ── конфиг с учётом контекста пары ───────────────────────────────────────────
    @property
    def config(self) -> Any:  # type: ignore[override]
        """Конфиг бота; в контексте пары — с её секциями `macross` / `freqai`."""
        base = self.__dict__.get("_cfg_global")
        pair = current_pair()
        return merged_config(base, pair) if pair is not None else base

    @config.setter
    def config(self, value: Any) -> None:
        self.__dict__["_cfg_global"] = value

    def bot_start(self, **kwargs) -> None:
        """Общие параметры (как у базового класса), затем — значения каждой пары из `macross_pairs`."""
        super().bot_start(**kwargs)
        pairs = list(((self.__dict__.get("_cfg_global") or {}).get("macross_pairs") or {}).keys())
        self.__dict__["_pp_collect"] = True
        try:
            for pair in pairs:
                with use_pair(pair):
                    super().bot_start(**kwargs)
        finally:
            self.__dict__["_pp_collect"] = False
        for pair in pairs:
            with use_pair(pair):
                s, l, k = self._ma_params()
                heads = list((self.config or {}).get("freqai", {}).get("macross_heads", []))
                gate = (self.config or {}).get("macross", {}).get("gate", "score")
                logger.info(f"MACross-pf {pair}: {k} {s}/{l} · стоп {self.sl_mult} тейк {self.tp_mult} ATR · "
                            f"барьер {self.max_bars} · гейт {gate} q{self.pred_quantile} · головы {heads} · "
                            f"runner '{self.runner_mode}' {self.runner_trail_atr}")

    # ── вызовы с известной парой: включить контекст ─────────────────────────────────
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        with use_pair(pair):
            return super().leverage(pair, current_time, current_rate, proposed_leverage, max_leverage,
                                    entry_tag, side, **kwargs)

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        with use_pair(metadata.get("pair")):
            return super().feature_engineering_standard(dataframe, metadata, **kwargs)

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        with use_pair(metadata.get("pair")):
            return super().set_freqai_targets(dataframe, metadata, **kwargs)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        with use_pair(metadata.get("pair")):
            return super().populate_indicators(dataframe, metadata)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        with use_pair(metadata.get("pair")):
            return super().populate_entry_trend(dataframe, metadata)

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        with use_pair(metadata.get("pair")):
            return super().populate_exit_trend(dataframe, metadata)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        with use_pair(pair):
            return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit,
                                           after_fill, **kwargs)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        with use_pair(pair):
            return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
        with use_pair(pair):
            return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time,
                                               entry_tag, side, **kwargs)

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float],
                            max_stake: float, leverage: float, entry_tag: Optional[str],
                            side: str, **kwargs) -> float:
        with use_pair(pair):
            return super().custom_stake_amount(pair, current_time, current_rate, proposed_stake, min_stake,
                                               max_stake, leverage, entry_tag, side, **kwargs)


# пер-парные атрибуты (дескрипторы данных перекрывают запись в __dict__ экземпляра из bot_start базового класса)
for _name in PP_ATTRS:
    setattr(MACrossFreqAI_4h_pf, _name, _PairAttr(_name))
del _name
