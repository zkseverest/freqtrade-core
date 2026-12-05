"""
PPRFreqAI_V5_050526_ST — V5_050526 + двухфазный Supertrend выход
=================================================================
Наследует PPRFreqAI_V5_050526 (таргеты 8h/16h/24h, day/week диапазон вместо фракталов).

Добавлена механика выхода из PPRFreqAI_v5_M_T4_L2_C5_ST:

── Фаза 1 (tp_reached=False) ────────────────────────────────────────────────
  SL:  за prev_low/prev_high (super().custom_stoploss без изменений)
  TP достигнут + ST попутный  → tp_reached=True, удерживаем (Фаза 2)
  TP достигнут + ST против нас → 'tp_long' / 'tp_short' (обычный выход)

── Фаза 2 (tp_reached=True) ─────────────────────────────────────────────────
  SL:  max(ST, entry) для лонга / min(ST, entry) для шорта + breakeven floor
  Выход: ST развернулся → 'supertrend_exit'
  Time exit: >96h с момента открытия → 'max_time_exit' (обе фазы)

── Защита от зомби (из C5_ST) ───────────────────────────────────────────────
  max_sl_pct = 10%: если SL > 10% от entry → блокируем вход
  bot_loop_start: явный 86400s (24h) таймаут temp-ключей
  return None (не 1) когда info is None → глобальный -10% stoploss

── Supertrend ────────────────────────────────────────────────────────────────
  period=10, multiplier=1 (tight, как PinBarFreqAI_v0_1)
  Используем self._supertrend() (@staticmethod из PPRFreqAI_v1)

Конфиг: config_ppr_v5_050526_bt.json (те же пары, тот же период — прямое сравнение)
Identifier: ppr_v5_050526_bt1 (без переобучения — сравниваем только механику выхода)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, stoploss_from_absolute

from PPRFreqAI_V5_050526 import PPRFreqAI_V5_050526

logger = logging.getLogger(__name__)


class PPRFreqAI_V5_050526_ST(PPRFreqAI_V5_050526):
    """
    V5_050526 (таргеты 8h/16h/24h + day/week features) + двухфазный ST выход.

    Та же модель (ppr_v5_050526_bt1) — сравниваем только влияние ST выхода.
    """

    # ── ФИЛЬТР АНОМАЛЬНЫХ SL (flash crash защита) ────────────────────────────
    # При плече 10×: SL 10% = потеря 100% маржи. max_sl_pct=0.10 = hard cap.
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.10, space="buy", optimize=False)

    # ── SUPERTREND ─────────────────────────────────────────────────────────────
    supertrend_period     = IntParameter(5, 21, default=10, space="sell", optimize=False)
    supertrend_multiplier = IntParameter(1, 4,  default=1,  space="sell", optimize=False)

    # ── TIME EXIT: обе фазы ───────────────────────────────────────────────────
    # Переопределяем v5_M.max_trade_hours (default=28h) → 96h
    max_trade_hours = IntParameter(24, 168, default=96, step=24, space="sell", optimize=False)

    # ═══════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ: добавляем ST колонки для управления сделкой
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        super() → PPR паттерн + freqai.start() + все фичи V5_050526.
        Добавляем supertrend / supertrend_dir для Phase 2 логики.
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
    # CONFIRM TRADE ENTRY: max_sl_pct + tp_reached=False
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
        1. super() → создаёт trade_data с sl/tp (PPRFreqAI_v5_M).
        2. max_sl_pct: SL > 10% от entry → блокируем (flash crash guard).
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

        entry_price = info["entry_price"]
        sl_price    = info["sl_price"]
        if entry_price > 0:
            sl_dist = abs(entry_price - sl_price) / entry_price
            if sl_dist > float(self.max_sl_pct.value):
                logger.info(
                    "%s — пропуск: SL %.1f%% > max_sl_pct %.1f%% (flash crash guard)",
                    pair, sl_dist * 100, float(self.max_sl_pct.value) * 100,
                )
                del self.trade_data[temp_key]
                return False

        info["tp_reached"] = False
        return True

    # ═══════════════════════════════════════════════════════════════════════
    # BOT LOOP START: явный 86400s таймаут
    # ═══════════════════════════════════════════════════════════════════════

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """
        Очистка temp-ключей старше 24h (86400s).
        Переопределяем v1 (30h) → 24h для надёжности при лимитных ордерах.
        """
        keys_to_remove = []
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and "_" in key:
                try:
                    ts = float(key.split("_")[-1])
                    if current_time.timestamp() - ts > 86400:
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
        Фаза 1: super() → pivot SL за prev_low/prev_high.
        Фаза 2: SL = max(ST, entry) лонг / min(ST, entry) шорт (breakeven floor).

        return None (не 1!) при отсутствии данных → глобальный -10%.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # ← обязательно None, не 1

        if not info.get("tp_reached"):
            return super().custom_stoploss(
                pair, trade, current_time, current_rate,
                current_profit, after_fill, **kwargs,
            )

        # ── Фаза 2: ST trailing + breakeven floor ────────────────────────
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return 1

        entry_price = info["entry_price"]
        st_level    = float(df.iloc[-1]["supertrend"])

        if np.isnan(st_level) or st_level <= 0:
            sl_price = entry_price
        elif not trade.is_short:
            sl_price = max(st_level, entry_price)
        else:
            sl_price = min(st_level, entry_price)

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
    # CUSTOM EXIT: двухфазный + time exit для обеих фаз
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
        Общий time exit (обе фазы): >96h → 'max_time_exit'.

        Фаза 1: TP + ST попутный → tp_reached=True (Фаза 2)
                TP + ST против   → 'tp_long' / 'tp_short'
        Фаза 2: ST развернулся   → 'supertrend_exit'
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Пропускаем первую свечу после входа
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        # ── Time exit — обе фазы ─────────────────────────────────────────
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

        # ── Фаза 2: держим до разворота ST ──────────────────────────────
        if info.get("tp_reached"):
            if is_long  and st_dir != 1:
                return "supertrend_exit"
            if not is_long and st_dir != -1:
                return "supertrend_exit"
            return None

        # ── Фаза 1: проверяем TP ────────────────────────────────────────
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
        return "V5_050526_ST_1.0"
