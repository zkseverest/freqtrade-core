"""
PinBarFreqAI v0_5_noST — v0_5 без Supertrend выхода
====================================================

Изменение: Supertrend выход полностью отключён.
- Фаза 1: SL от экстремума пин-бара.
- При достижении TP → всегда 'take_profit' (без перехода в Фазу 2).
- Supertrend вычисляется в populate_indicators (унаследован), но не используется в выходах.

Цель: оценить вклад Supertrend трейлинга в итоговый результат.
Модель: та же (identifier = pinbar_v0_5_bt25_31p), предсказания из кэша.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import stoploss_from_absolute

from PinBarFreqAI_v0_5 import PinBarFreqAI_v0_5

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0_5_noST(PinBarFreqAI_v0_5):
    """
    v0_5 без Supertrend выхода: при TP — сразу выходим, ST трейлинг отсутствует.

    custom_stoploss: только Фаза 1 (SL от экстремума пин-бара).
    custom_exit: TP → всегда 'take_profit', Phase 2 не активируется.
    """

    # ═══════════════════════════════════════════════════════════════════════
    # CUSTOM STOPLOSS: только Фаза 1, без ST трейлинга
    # ═══════════════════════════════════════════════════════════════════════

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """
        Только Фаза 1: SL от экстремума пин-бара.
        Фаза 2 (ST трейлинг) отсутствует.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # Применить stoploss из конфига (-0.10)

        sl_price = info['sl_price']

        # Защита: SL не должен быть хуже текущей цены
        if not trade.is_short and sl_price >= current_rate:
            return 1
        if trade.is_short and sl_price <= current_rate:
            return 1

        return stoploss_from_absolute(
            sl_price,
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # CUSTOM EXIT: TP → всегда выходим (без Phase 2)
    # ═══════════════════════════════════════════════════════════════════════

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float,
                    **kwargs) -> Optional[str]:
        """
        При достижении TP → всегда 'take_profit'.
        Фаза 2 (удержание с ST трейлингом) не активируется.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Пропускаем первую 1h свечу после входа
        if info.get('entry_time'):
            if 0 < (current_time - info['entry_time']).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        c        = df.iloc[-1]
        tp_price = info['tp_price']
        is_long  = not trade.is_short

        tp_hit = (is_long     and float(c['high']) >= tp_price) or \
                 (not is_long and float(c['low'])  <= tp_price)

        if tp_hit:
            return 'take_profit'

        return None

    def version(self) -> str:
        return "0.5.1-noST"
