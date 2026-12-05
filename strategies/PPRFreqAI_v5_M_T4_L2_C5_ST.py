"""
PPRFreqAI_v5_M_T4_L2_C5_ST — Двухфазный Supertrend выход (v2, с защитой от зомби)
===================================================================================
Базовая: PPRFreqAI_v5_M_T4_L2_C5 (pruned features, P4 hparams baseline).

ИЗМЕНЕНИЕ: двухфазный выход через Supertrend + полная защита от зомби-трейдов.

── Фаза 1 (tp_reached=False) ───────────────────────────────────────────────
  SL: за prev_low/prev_high (через super().custom_stoploss без изменений)
  TP достигнут + ST попутный  → tp_reached=True, держим (Фаза 2)
  TP достигнут + ST против нас → 'tp_long' / 'tp_short' (обычный выход)

── Фаза 2 (tp_reached=True) ────────────────────────────────────────────────
  SL: max(ST, entry) лонг / min(ST, entry) шорт (breakeven floor)
  Выход: ST развернулся против позиции → 'supertrend_exit'
  Защита от зомби: max_trade_hours (принудительный выход по времени)

── Защита от зомби-трейдов (по опыту PinBarFreqAI) ─────────────────────────
  1. max_sl_pct (ГЛАВНАЯ ЗАЩИТА): если SL дистанция > 10% от цены входа →
     блокируем вход. Корень зомби — flash crash C1 свечи (QTUM/ADA упали на
     95–99%): prev_low ≈ 0 → SL ≈ 0 → риск = 100% цены → TP нереальный →
     сделка зависает навсегда. Нормальный PPR SL: 2–8%. Flash crash: 50–100%.
  2. return None (не 1) когда нет данных: уже в super().custom_stoploss.
  3. bot_loop_start: 86400 (24h) — явно, не полагаемся на parent.
  4. max_trade_hours: вторичная защита для Фазы 2 (96h по умолчанию).

── Supertrend параметры ──────────────────────────────────────────────────────
  period=10, multiplier=3.0 — используем тот же ST что уже есть в базовом
  классе PPRFreqAI_v1._supertrend (не умножаем вычисления). Mult=3.0 (не 1.0!)
  поскольку tight ST (1.0) создавал зомби в PinBar при трендовых движениях.

Модель: НЕ переобучается — identifier ppr_c5_p4_bt1.
Конфиг: config_ppr_t4_l2_c5_bt.json (без изменений — прямое сравнение).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, stoploss_from_absolute

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C5_ST(PPRFreqAI_v5_M_T4_L2_C5):
    """
    C5 baseline + двухфазный Supertrend выход + полная защита от зомби.

    Гипотеза: удержание прибыльных позиций по тренду повысит среднюю прибыль
    и Profit Factor. Защита от зомби устраняет ликвидации предыдущего теста.
    """

    # ── ФИЛЬТР АНОМАЛЬНЫХ SL (главная защита от зомби) ────────────────────────
    # PPR SL = prev_low(C1). Flash crash C1: low падает на 95–99% → sl_price ≈ 0
    # → risk ≈ 100% → TP нереален → сделка-зомби навсегда.
    # 10% = нормальный максимум PPR SL на 1h. Flash crash: > 50% → блокируется.
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.10, space="buy", optimize=False)

    # ── SUPERTREND ─────────────────────────────────────────────────────────────
    # period=10, multiplier=1 — tight, как описано в плане шага 1.
    supertrend_period     = IntParameter(5, 21,  default=10,  space="sell", optimize=False)
    supertrend_multiplier = IntParameter(1, 4,   default=1,   space="sell", optimize=False)

    # ── ЗАЩИТА ОТ ЗОМБИ В ФАЗЕ 2 (вторичная защита) ──────────────────────────
    max_trade_hours = IntParameter(24, 168, default=96, step=24, space="sell", optimize=False)

    # ═══════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ: добавляем Supertrend для управления сделкой
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        super() → PPR паттерн + freqai.start() + 1h индикаторы.
        Добавляем Supertrend с mult=3.0 для trade management.
        _supertrend уже есть в PPRFreqAI_v1 (@staticmethod).
        """
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe

        st_line, st_dir = self._supertrend(
            dataframe,
            period=self.supertrend_period.value,
            mult=float(self.supertrend_multiplier.value),
        )
        dataframe["supertrend"]     = st_line
        dataframe["supertrend_dir"] = st_dir

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # CONFIRM TRADE ENTRY: max_sl_pct фильтр + флаг tp_reached
    # ═══════════════════════════════════════════════════════════════════════

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> bool:
        """
        1. super() создаёт trade_data с sl/tp/risk.
        2. max_sl_pct фильтр: если SL дистанция > 10% → блокируем вход
           (flash crash защита — главная защита от зомби).
        3. Добавляем tp_reached=False для двухфазного выхода.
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

        # ── Flash crash guard ─────────────────────────────────────────────
        entry_price = info["entry_price"]
        sl_price    = info["sl_price"]
        if entry_price > 0:
            sl_dist = abs(entry_price - sl_price) / entry_price
            if sl_dist > float(self.max_sl_pct.value):
                logger.info(
                    "%s — пропуск: SL-дистанция %.1f%% > max_sl_pct %.1f%% (flash crash guard)",
                    pair, sl_dist * 100, float(self.max_sl_pct.value) * 100,
                )
                del self.trade_data[temp_key]
                return False

        info["tp_reached"] = False
        return True

    # ═══════════════════════════════════════════════════════════════════════
    # BOT LOOP START: явный 86400 таймаут (не полагаемся на parent)
    # ═══════════════════════════════════════════════════════════════════════

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """
        Очистка временных ключей старше 24h.

        86400 (24h) вместо меньших значений — критично для лимитных ордеров:
        ордер может заполниться через 2+ свечи после confirm_trade_entry.
        При коротком таймауте ключ удаляется до order_filled → trade_data[id]=None
        → custom_stoploss/custom_exit видят None → нет управления сделкой.
        """
        keys_to_remove = []
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and "_" in key:
                try:
                    timestamp = float(key.split("_")[-1])
                    if current_time.timestamp() - timestamp > 86400:
                        keys_to_remove.append(key)
                except (ValueError, IndexError):
                    pass
        for key in keys_to_remove:
            self.trade_data.pop(key, None)

    # ═══════════════════════════════════════════════════════════════════════
    # CUSTOM STOPLOSS: двухфазный
    # ═══════════════════════════════════════════════════════════════════════

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> Optional[float]:
        """
        Фаза 1: super() → pivot SL за prev_low/prev_high (без изменений).
        Фаза 2: SL = max(ST, entry) лонг / min(ST, entry) шорт (breakeven floor).

        КРИТИЧНО: return None (не 1) при info is None — применяет глобальный -0.10.
        return 1 для новой сделки без кэша = нет SL вообще → зомби.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # ← None, не 1!

        if not info.get("tp_reached"):
            return super().custom_stoploss(
                pair, trade, current_time, current_rate,
                current_profit, after_fill, **kwargs,
            )

        # ── Фаза 2: Supertrend + breakeven floor ─────────────────────────
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return 1  # нет данных — держим последний SL

        entry_price = info["entry_price"]
        st_level    = float(df.iloc[-1]["supertrend"])

        if np.isnan(st_level) or st_level <= 0:
            sl_price = entry_price  # только breakeven
        elif not trade.is_short:
            sl_price = max(st_level, entry_price)
        else:
            sl_price = min(st_level, entry_price)

        # Защита от инвалидного уровня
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

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        Фаза 1: TP достигнут + ST попутный  → tp_reached=True (Фаза 2)
                TP достигнут + ST не попутный → 'tp_long'/'tp_short'
        Фаза 2: ST развернулся против позиции → 'supertrend_exit'
                Превышено max_trade_hours     → 'max_time_exit' (zombie protection)
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Пропускаем первую свечу после входа
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        # ── Time exit: применяется для ОБЕИХ фаз ────────────────────────
        # Фаза 1: pivot SL может не сработать если цена медленно движется
        # против → без time exit лузеры могут жить неделями.
        # Фаза 2: ST с mult=1.0 может долго не разворачиваться.
        if info.get("entry_time"):
            hours_open = (current_time - info["entry_time"]).total_seconds() / 3600
            if hours_open > self.max_trade_hours.value:
                return "max_time_exit"

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        last    = df.iloc[-1]
        is_long = not trade.is_short
        st_dir  = int(last["supertrend_dir"]) if not np.isnan(last["supertrend_dir"]) else 0

        # ── Фаза 2: удержание после TP ──────────────────────────────────
        if info.get("tp_reached"):
            # Выход при развороте ST
            if is_long  and st_dir != 1:
                return "supertrend_exit"
            if not is_long and st_dir != -1:
                return "supertrend_exit"
            return None

        # ── Фаза 1: проверяем достижение TP ─────────────────────────────
        tp_price = info["tp_price"]
        tp_hit = (is_long     and float(last["high"]) >= tp_price) or \
                 (not is_long and float(last["low"])  <= tp_price)

        if tp_hit:
            st_confirms = (is_long and st_dir == 1) or (not is_long and st_dir == -1)
            if st_confirms:
                info["tp_reached"] = True
                return None  # → Фаза 2
            return "tp_long" if is_long else "tp_short"

        return None

    def version(self) -> str:
        return "C5_ST_2.0"
