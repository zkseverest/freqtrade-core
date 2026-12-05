"""
PinBarFreqAI v0_1 — v0 (произвольное определение) + двухфазный Supertrend выход
=================================================================================

Добавлено относительно v0:
- Supertrend индикатор (ATR-based, ручная реализация как в PinBarH1_v2_0)
- Параметры: supertrend_period=10, supertrend_multiplier=1.0
- max_sl_pct: фильтр аномальных пин-баров (flash crash). Если расстояние
  от цены входа до SL > max_sl_pct в % от цены — сделка пропускается.
  Default 0.10 (10%). Предотвращает zombie trades от flash crash свечей.
- order_filled → перенос temp_key → trade.id
- Двухфазный custom_stoploss:
    Фаза 1 (tp_reached=False): SL от экстремума пин-бара (intra-candle)
    Фаза 2 (tp_reached=True):  SL = max(ST, entry) для лонга,
                                     min(ST, entry) для шорта + breakeven floor
- Двухфазный custom_exit:
    Фаза 1: TP достигнут + ST подтверждает → tp_reached=True (держим)
            TP достигнут, ST против нас    → 'take_profit'
    Фаза 2: ST развернулся → 'supertrend_exit'
- bot_loop_start → очистка устаревших temp ключей

Паттерн (как v0): body ≤ 40%, signal_wick ≥ 45%, signal/opposite ≥ 1.5×
FreqAI: таргеты T4 (5 горизонтов), признаки и модель без изменений от v0.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IntParameter, DecimalParameter, stoploss_from_absolute

from PinBarFreqAI_v0 import PinBarFreqAI_v0

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0_1(PinBarFreqAI_v0):
    """
    PinBarFreqAI v0_1: произвольное определение пин-бара + FreqAI T4 + Supertrend выход.

    Фаза 1: SL от экстремума пин-бара, TP при rr_ratio.
    Фаза 2 (если ST подтверждает TP): держим с ST-трейлингом + breakeven floor.
    Выход из Фазы 2: разворот Supertrend → 'supertrend_exit'.
    """

    # ── ПАРАМЕТРЫ SUPERTREND ──────────────────────────────────────────────────
    supertrend_period     = IntParameter(5, 21, default=10, space="sell")
    supertrend_multiplier = DecimalParameter(0.5, 3.0, default=1.0, space="sell")

    # ── ФИЛЬТР АНОМАЛЬНЫХ SL (flash crash защита) ────────────────────────────
    # Если расстояние от цены входа до SL > max_sl_pct от цены — пропускаем.
    # 10% = нормальный максимум для пин-бара на 1h. Flash crash: ~95% → отсекается.
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.10, space="buy", optimize=False)

    # ── PLOT CONFIG ───────────────────────────────────────────────────────────
    plot_config = {
        "main_plot": {
            "sma_trend":  {"color": "orange"},
            "supertrend": {"color": "purple"},
        },
        "subplots": {
            "Signals": {
                "pin_long_mark":  {"color": "green", "type": "bar"},
                "pin_short_mark": {"color": "red",   "type": "bar"},
            },
            "Targets": {
                "&-ret_4h":  {"color": "lightblue"},
                "&-ret_12h": {"color": "blue"},
                "&-ret_20h": {"color": "darkblue"},
            },
        },
    }

    # ═══════════════════════════════════════════════════════════════════════
    # SUPERTREND (ручная реализация, как PinBarH1_v2_0)
    # ═══════════════════════════════════════════════════════════════════════

    def _compute_supertrend(self, dataframe: DataFrame,
                             period: int, multiplier: float):
        """
        Supertrend индикатор.

        Upper band: (hl2 + mult×ATR) — затягивается вниз.
        Lower band: (hl2 - mult×ATR) — затягивается вверх.
        Direction: 1 = бычий (цена выше lower_band), -1 = медвежий.

        Возвращает: (supertrend Series, direction Series).
        """
        import talib.abstract as ta

        atr_vals  = ta.ATR(dataframe, timeperiod=period).values
        hl2       = ((dataframe['high'] + dataframe['low']) / 2.0).values
        close     = dataframe['close'].values

        n          = len(dataframe)
        upper_raw  = hl2 + multiplier * atr_vals
        lower_raw  = hl2 - multiplier * atr_vals
        upper      = upper_raw.copy()
        lower      = lower_raw.copy()
        st         = np.full(n, np.nan)
        direction  = np.zeros(n, dtype=int)

        # Первая ненулевая ATR свеча
        start = 0
        for i in range(n):
            if not np.isnan(atr_vals[i]):
                start = i
                break

        if start >= n - 1:
            return (
                DataFrame({'st': st}, index=dataframe.index)['st'],
                DataFrame({'d': direction}, index=dataframe.index)['d'],
            )

        st[start]        = upper[start]
        direction[start] = -1

        for i in range(start + 1, n):
            if np.isnan(atr_vals[i]):
                st[i]        = st[i - 1]
                direction[i] = direction[i - 1]
                continue

            # Upper band — только уменьшается (если предыдущий close не пробил вверх)
            if close[i - 1] > upper[i - 1]:
                upper[i] = upper_raw[i]
            else:
                upper[i] = min(upper_raw[i], upper[i - 1])

            # Lower band — только увеличивается (если предыдущий close не пробил вниз)
            if close[i - 1] < lower[i - 1]:
                lower[i] = lower_raw[i]
            else:
                lower[i] = max(lower_raw[i], lower[i - 1])

            # Направление
            if direction[i - 1] == -1:           # медвежий → ST на upper
                if close[i] > upper[i]:           # пробой вверх → бычий
                    st[i]        = lower[i]
                    direction[i] = 1
                else:
                    st[i]        = upper[i]
                    direction[i] = -1
            else:                                  # бычий → ST на lower
                if close[i] < lower[i]:            # пробой вниз → медвежий
                    st[i]        = upper[i]
                    direction[i] = -1
                else:
                    st[i]        = lower[i]
                    direction[i] = 1

        idx = dataframe.index
        return (
            DataFrame({'st': st}, index=idx)['st'],
            DataFrame({'d': direction}, index=idx)['d'],
        )

    # ═══════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ: добавляем Supertrend поверх v0
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Вызываем v0 индикаторы (пин-бар + FreqAI), добавляем Supertrend."""
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe

        dataframe['supertrend'], dataframe['supertrend_dir'] = self._compute_supertrend(
            dataframe,
            period=self.supertrend_period.value,
            multiplier=float(self.supertrend_multiplier.value),
        )
        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ПОДТВЕРЖДЕНИЕ ВХОДА: добавляем флаг tp_reached
    # ═══════════════════════════════════════════════════════════════════════

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                            rate: float, time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """
        Вызываем super() (сохраняет SL/TP в trade_data),
        затем:
        1. Проверяем max_sl_pct — если SL слишком далеко (flash crash), пропускаем.
        2. Добавляем флаг tp_reached=False к созданной записи.
        """
        result = super().confirm_trade_entry(
            pair, order_type, amount, rate, time_in_force,
            current_time, entry_tag, side, **kwargs,
        )
        if not result:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        info = self.trade_data.get(temp_key)
        if info is None:
            return False

        # Фильтр: дистанция SL не должна превышать max_sl_pct от цены входа
        entry_price = info['entry_price']
        sl_price    = info['sl_price']
        if entry_price > 0:
            sl_dist = abs(entry_price - sl_price) / entry_price
            if sl_dist > self.max_sl_pct.value:
                logger.info(
                    f"{pair} — пропуск: SL-дистанция {sl_dist:.1%} > max_sl_pct "
                    f"{self.max_sl_pct.value:.1%} (flash crash guard)"
                )
                del self.trade_data[temp_key]
                return False

        info['tp_reached'] = False
        return True

    # ═══════════════════════════════════════════════════════════════════════
    # ORDER FILLED: переносим temp_key → trade.id
    # ═══════════════════════════════════════════════════════════════════════

    def order_filled(self, pair: str, trade: Trade, order: Any,
                     current_time: datetime, **kwargs) -> None:
        """Переносим данные из временного ключа в постоянный (trade.id)."""
        side = 'long' if not trade.is_short else 'short'
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data['entry_time'] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    # ═══════════════════════════════════════════════════════════════════════
    # CUSTOM STOPLOSS: двухфазный
    # ═══════════════════════════════════════════════════════════════════════

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """
        Фаза 1 (tp_reached=False): SL от экстремума пин-бара.
        Фаза 2 (tp_reached=True):  SL = max(ST, entry) для лонга,
                                        min(ST, entry) для шорта.
                                   Breakeven floor: Фаза 2 никогда не даёт убыток.

        ВАЖНО: возвращаем None (не 1) когда нет данных — чтобы freqtrade применил
        глобальный stoploss из конфига. return 1 = "оставить текущий" = нет SL для
        новой сделки → зомби-трейд.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # None = применить начальный stoploss из конфига (-0.10)

        if info.get('tp_reached'):
            # ── Фаза 2: Supertrend + breakeven floor ─────────────────────
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe.empty:
                return 1

            entry_price = info['entry_price']
            st_level    = float(dataframe.iloc[-1]['supertrend'])

            if np.isnan(st_level) or st_level <= 0:
                # ST недоступен — только breakeven
                sl_price = entry_price
            elif not trade.is_short:
                sl_price = max(st_level, entry_price)
            else:
                sl_price = min(st_level, entry_price)

            # Защита от инвалидного уровня (выше цены для лонга / ниже для шорта)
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

        # ── Фаза 1: SL от экстремума пин-бара ───────────────────────────
        sl_price = info['sl_price']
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
    # CUSTOM EXIT: двухфазный
    # ═══════════════════════════════════════════════════════════════════════

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float,
                    **kwargs) -> Optional[str]:
        """
        Фаза 1 (tp_reached=False):
            - TP достигнут + ST подтверждает → tp_reached=True, держим (Фаза 2)
            - TP достигнут, ST против нас    → 'take_profit'
        Фаза 2 (tp_reached=True):
            - ST развернулся против позиции  → 'supertrend_exit'
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # Нет данных — нет кастомного выхода (глобальный SL защитит)

        # Пропускаем первую 1h свечу после входа
        if info.get('entry_time'):
            if 0 < (current_time - info['entry_time']).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        c        = df.iloc[-1]
        tp_price = info['tp_price']
        st_dir   = int(c['supertrend_dir']) if not np.isnan(c['supertrend_dir']) else 0
        is_long  = not trade.is_short

        # ── Фаза 2: удержание после TP ──────────────────────────────────
        if info.get('tp_reached'):
            if is_long  and st_dir != 1:
                return 'supertrend_exit'
            if not is_long and st_dir != -1:
                return 'supertrend_exit'
            return None

        # ── Фаза 1: проверка достижения TP ──────────────────────────────
        tp_hit = (is_long     and float(c['high']) >= tp_price) or \
                 (not is_long and float(c['low'])  <= tp_price)

        if tp_hit:
            st_confirms = (is_long and st_dir == 1) or (not is_long and st_dir == -1)
            if st_confirms:
                # ST попутный → переходим в Фазу 2, продолжаем держать
                info['tp_reached'] = True
                return None
            # ST не подтверждает → обычный TP
            return 'take_profit'

        return None

    # ═══════════════════════════════════════════════════════════════════════
    # ОЧИСТКА КЭША
    # ═══════════════════════════════════════════════════════════════════════

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Очистка устаревших временных ключей в кэше (> 24 часов).

        ВАЖНО: таймаут 24h (не 1h!) — иначе при лимитных ордерах, которые заполняются
        через 2+ свечи, ключ удалялся до вызова order_filled → trade_data[trade.id] = None
        → custom_stoploss возвращал 1 → зомби-трейд на весь бэктест.
        """
        keys_to_remove = []
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and '_' in key:
                try:
                    timestamp = float(key.split('_')[-1])
                    if current_time.timestamp() - timestamp > 86400:  # 24h вместо 1h
                        keys_to_remove.append(key)
                except (ValueError, IndexError):
                    pass
        for key in keys_to_remove:
            self.trade_data.pop(key, None)

    def version(self) -> str:
        return "0.1.0"
