"""
PinBarFreqAI v2 — пин-бар паттерн (ratio-based) + FreqAI T4 Multi-Horizon таргеты
====================================================================================

Архитектура:
  Наследует PPRFreqAI_v5_M, заменяет паттерн PPR на пин-бар.
  Все механики выходов, feature engineering база (VWAP, Ichimoku, KC,
  Supertrend, Fractals, 4h/1d контекст) — без изменений от родителя.

Паттерн (v2 definition, ratio-based, как PinBarH1_v2_0):
  Бычий пин-бар (LONG):
    - нижняя тень ≥ 2 × тело
    - нижняя тень ≥ 2 × верхняя тень
    - close > SMA(sma_period) — восходящий тренд
  Медвежий пин-бар (SHORT):
    - верхняя тень ≥ 2 × тело
    - верхняя тень ≥ 2 × нижняя тень
    - close < SMA(sma_period) — нисходящий тренд
  Цвет свечи не имеет значения.
  Отличие от v1: нет пороговых условий по %-от-диапазона,
    только чистые соотношения компонентов свечи.

Новые признаки (feature_engineering_standard):
  Группа A — анатомия пин-бара (текущая свеча):
    pb_body_pct, pb_upper/lower_wick_pct, pb_wick_dominance,
    pb_upper/lower_wick_body_ratio, pb_color, pb_range_vs_avg
  Группа B — контекст (3 свечи перед пин-баром):
    ctx_c{1,2,3}: color, body_pct, wick_dom, range_ratio
    ctx_all_bullish/bearish (3-свечной тренд)
    ctx_3bar_return (return за 3 свечи)
    ctx_bull_pct_5 (% бычьих свечей за 5 баров)

Таргеты (T4, как PPRFreqAI_v5_M_T4):
  &-ret_4h, &-ret_8h, &-ret_12h, &-ret_16h, &-ret_20h
  Формула: rolling mean return (официальный шаблон)

SL/TP (адаптировано для пин-бара):
  SL: low пин-бара × (1 - offset) для лонга
      high пин-бара × (1 + offset) для шорта
  Вход: close пин-бара (как в v5_M)
  TP: entry ± risk × rr_ratio
  Хард-экзит: max_trade_hours

Модель: LightGBMRegressorMultiTarget (как T4_L2)
Плечо: 2.0 (фиксированное)
Таймфрейм: 1h
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IntParameter, DecimalParameter

from PPRFreqAI_v5_M import PPRFreqAI_v5_M

logger = logging.getLogger(__name__)


class PinBarFreqAI_v2(PPRFreqAI_v5_M):
    """
    PinBar + FreqAI v2 (ratio-based definition).

    Отличие от v1: паттерн определяется только соотношениями компонентов
    (тень ≥ 2×тело, тень ≥ 2×противоположная тень) без пороговых %
    от диапазона. Аналог PinBarH1_v2_0.

    Таргеты T4 (5 горизонтов). Всё остальное от PPRFreqAI_v5_M.
    """

    INTERFACE_VERSION = 3

    # ── TIMEFRAME ────────────────────────────────────────────────────────────
    timeframe = "1h"

    # startup_candle_count наследуется от v5 (200):
    # достаточно для Ichimoku(52+26=78) + rolling(50) + ATR(20) + SMA(48) + запас

    # ── ПАРАМЕТР: период SMA для фильтра тренда ──────────────────────────────
    # При hyperopt оптимизирует порог детекции тренда, не требует переобучения
    # (pin bar маски меняются, ML предсказания остаются из кэша).
    sma_period = IntParameter(12, 48, default=24, space="buy")

    # Flash crash guard: пропускать если SL дальше max_sl_pct от цены входа.
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.10, space="buy", optimize=False)

    # Все остальные параметры наследуются:
    #   min_return (v5)           — порог согласованности таргетов
    #   rr_ratio (v1)             — R:R для TP
    #   max_trade_hours (v5_M)    — хард-экзит по времени
    #   entry_threshold (v1)      — НЕ используется (заменено min_return в T4)

    # ── PLOT CONFIG ───────────────────────────────────────────────────────────
    plot_config = {
        "main_plot": {
            "sma_trend": {"color": "orange"},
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
    # ИНДИКАТОРЫ: пин-бар вместо PPR
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Детекция пин-бара (v2 ratio-based definition) + SMA тренд-фильтр.
        Условие: сигнальная тень ≥ 2×тело И сигнальная тень ≥ 2×противоположная.
        FreqAI вызывается ПОСЛЕДНИМ (обязательный порядок).
        """
        if dataframe.empty:
            return dataframe

        # ── SMA фильтр тренда ─────────────────────────────────────────────
        dataframe["sma_trend"] = (
            dataframe["close"].rolling(window=self.sma_period.value).mean()
        )

        # ── Компоненты свечи ──────────────────────────────────────────────
        # replace(0, nan) исключает нулевые бары (gap-бары, праздники)
        candle_range = (dataframe["high"] - dataframe["low"]).replace(0, np.nan)
        body          = abs(dataframe["close"] - dataframe["open"])
        upper_wick    = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick    = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        valid_bar = candle_range.notna()

        # ── Бычий пин-бар v2 (LONG сигнал) ───────────────────────────────
        # Ratio-based: нижняя тень ≥ 2×тело И нижняя тень ≥ 2×верхняя тень
        # Более чистое определение без произвольных % порогов.
        # Цвет свечи не важен.
        # SMA-фильтр отключён
        dataframe["bullish_pin"] = (
            valid_bar
            & (lower_wick >= 2 * body)                        # нижняя ≥ 2× тело
            & (lower_wick >= 2 * upper_wick)                  # нижняя ≥ 2× верхней
        )

        # ── Медвежий пин-бар v2 (SHORT сигнал) ───────────────────────────
        dataframe["bearish_pin"] = (
            valid_bar
            & (upper_wick >= 2 * body)                        # верхняя ≥ 2× тело
            & (upper_wick >= 2 * lower_wick)                  # верхняя ≥ 2× нижней
        )

        # Псевдонимы для SL (используются в confirm_trade_entry)
        dataframe["pb_high"] = dataframe["high"]
        dataframe["pb_low"]  = dataframe["low"]

        # Маркеры для графика
        dataframe["pin_long_mark"]  = np.where(dataframe["bullish_pin"], 1, 0)
        dataframe["pin_short_mark"] = np.where(dataframe["bearish_pin"], 1, 0)

        # ── FreqAI ПОСЛЕДНИМ ─────────────────────────────────────────────
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING: пин-бар анатомия + контекст
    # (добавляем поверх базовых v5 фич через super())
    # ═══════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызывает super() → получаем все фичи из PPRFreqAI_v5:
          время, PPR-структура (предыдущие свечи), VWAP, Ichimoku,
          Keltner channels, Supertrend, фракталы, 4h контекст, 1d контекст.

        Затем добавляем специфические пин-бар признаки:
          A. Анатомия текущей свечи (пин-бара)
          B. Контекст — 3 свечи перед пин-баром
        """
        # ── Базовые фичи от PPRFreqAI_v5 ─────────────────────────────────
        dataframe = super().feature_engineering_standard(
            dataframe, metadata, **kwargs
        )
        if dataframe.empty:
            return dataframe

        # ── Общие компоненты свечи ────────────────────────────────────────
        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body         = abs(dataframe["close"] - dataframe["open"])
        upper_wick   = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        # Скользящий средний диапазон (для нормировки размера свечи)
        avg_range_14 = candle_range.rolling(14, min_periods=5).mean()

        # ══════════════════════════════════════════════════════════════════
        # ГРУППА A: АНАТОМИЯ ПИН-БАРА (текущая свеча)
        # ══════════════════════════════════════════════════════════════════

        # Доли компонентов в диапазоне свечи
        dataframe["%-pb_body_pct"]        = (body        / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_lower_wick_pct"]  = (lower_wick  / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_upper_wick_pct"]  = (upper_wick  / candle_range).clip(0.0, 1.0)

        # Соотношение тени к телу (ключевой признак пин-бара):
        #   > 2.0 — классический пин-бар
        #   0.5–2.0 — нечёткий пин-бар (обычная свеча с хвостом)
        dataframe["%-pb_lower_wick_body_ratio"] = (
            lower_wick / (body + 1e-9)
        ).clip(0.0, 20.0)
        dataframe["%-pb_upper_wick_body_ratio"] = (
            upper_wick / (body + 1e-9)
        ).clip(0.0, 20.0)

        # Доминирование тени:
        #   +1.0 = нижняя тень занимает весь диапазон → сильный бычий пин-бар
        #   -1.0 = верхняя тень занимает весь диапазон → сильный медвежий пин-бар
        #    0.0 = симметрично (дожи или обычная свеча)
        dataframe["%-pb_wick_dominance"] = (
            (lower_wick - upper_wick) / candle_range
        ).clip(-1.0, 1.0)

        # Цвет свечи (бычья/медвежья — для пин-бара цвет вторичен, но модель учтёт)
        dataframe["%-pb_color"] = np.where(
            dataframe["close"] > dataframe["open"],  1.0,   # бычья
            np.where(
                dataframe["close"] < dataframe["open"], -1.0,  # медвежья
                0.0                                            # нейтральная (дожи)
            )
        )

        # Размер пин-бара относительно среднего за 14 свечей:
        #   > 1.5 — крупный пин-бар (сильный сигнал)
        #   < 0.7 — маленький пин-бар (слабый сигнал)
        dataframe["%-pb_range_vs_avg"] = (
            candle_range / avg_range_14
        ).clip(0.0, 5.0)

        # Размер тела относительно ATR-нормы
        atr_20 = (dataframe["high"] - dataframe["low"]).rolling(20, min_periods=10).mean()
        dataframe["%-pb_body_vs_atr"] = (body / (atr_20 + 1e-9)).clip(0.0, 3.0)

        # ══════════════════════════════════════════════════════════════════
        # ГРУППА B: КОНТЕКСТ (3 свечи перед пин-баром)
        # Важно для определения: есть ли нисходящий/восходящий тренд перед
        # разворотным пин-баром, или это разворот без тренда?
        # ══════════════════════════════════════════════════════════════════

        for i, shift in enumerate([1, 2, 3], 1):
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            b = abs(c - o)
            uw = h - pd.concat([c, o], axis=1).max(axis=1)
            lw = pd.concat([c, o], axis=1).min(axis=1) - l

            # Цвет контекстной свечи: нужен для определения паттернов
            dataframe[f"%-ctx_c{i}_color"] = np.where(
                c > o, 1.0,
                np.where(c < o, -1.0, 0.0)
            )

            # Доля тела (большое тело = трендовая свеча, маленькое = нерешительность)
            dataframe[f"%-ctx_c{i}_body_pct"] = (b / r).clip(0.0, 1.0)

            # Доминирование тени (характеристика отдельной контекстной свечи)
            dataframe[f"%-ctx_c{i}_wick_dom"] = (
                (lw - uw) / r
            ).clip(-1.0, 1.0)

            # Размер относительно среднего (крупные контекстные свечи = сильный тренд)
            dataframe[f"%-ctx_c{i}_range_ratio"] = (r / avg_range_14).clip(0.0, 5.0)

        # Направленность 3-свечного контекста
        # Паттерн 3 бычьих → ожидаем медвежий разворот-пин-бар
        # Паттерн 3 медвежьих → ожидаем бычий разворот-пин-бар
        c1_bull = (dataframe["close"].shift(1) > dataframe["open"].shift(1)).astype(float)
        c2_bull = (dataframe["close"].shift(2) > dataframe["open"].shift(2)).astype(float)
        c3_bull = (dataframe["close"].shift(3) > dataframe["open"].shift(3)).astype(float)

        # Все 3 свечи бычьи / медвежьи (1.0 или 0.0)
        dataframe["%-ctx_all_bullish"] = c1_bull * c2_bull * c3_bull
        dataframe["%-ctx_all_bearish"] = (1 - c1_bull) * (1 - c2_bull) * (1 - c3_bull)

        # Доходность за последние 3 свечи (контекстный тренд перед пин-баром)
        # Положительное = цена росла 3 свечи → ожидаем откат вниз → медвежий пин-бар
        dataframe["%-ctx_3bar_return"] = (
            dataframe["close"].shift(1) / (dataframe["close"].shift(4) + 1e-9) - 1
        ).clip(-0.15, 0.15)

        # Доля бычьих свечей среди последних 5 (направленность контекста)
        bull_5 = sum(
            (dataframe["close"].shift(i) > dataframe["open"].shift(i)).astype(float)
            for i in range(1, 6)
        )
        dataframe["%-ctx_bull_pct_5"] = bull_5 / 5.0

        # Максимальное движение контекста (range 3 свечей / avg range)
        # Показывает, был ли контекст "взрывным" или спокойным
        ctx_high_3 = pd.concat([
            dataframe["high"].shift(1),
            dataframe["high"].shift(2),
            dataframe["high"].shift(3),
        ], axis=1).max(axis=1)
        ctx_low_3 = pd.concat([
            dataframe["low"].shift(1),
            dataframe["low"].shift(2),
            dataframe["low"].shift(3),
        ], axis=1).min(axis=1)
        ctx_range_3 = ctx_high_3 - ctx_low_3 + 1e-9
        dataframe["%-ctx_3bar_range_ratio"] = (ctx_range_3 / avg_range_14).clip(0.0, 10.0)

        # ══════════════════════════════════════════════════════════════════
        # ГРУППА C: ФЛАГ ПАТТЕРНА (v2-специфичные признаки)
        #
        # Аналогично v1, но с ratio-based критериями:
        #   v2: нижняя тень ≥ 2×тело И нижняя тень ≥ 2×верхняя тень
        #
        # Отличие от v1: здесь нет пороговых % (0.40, 0.45).
        # Вместо них — чистые соотношения (×2 коэффициент).
        # Это создаёт другое распределение обучающих данных → другую модель.
        # ══════════════════════════════════════════════════════════════════

        # Бинарные флаги паттерна (из populate_indicators)
        if "bullish_pin" in dataframe.columns:
            dataframe["%-is_bullish_pin"] = dataframe["bullish_pin"].astype(float)
            dataframe["%-is_bearish_pin"] = dataframe["bearish_pin"].astype(float)
        else:
            dataframe["%-is_bullish_pin"] = 0.0
            dataframe["%-is_bearish_pin"] = 0.0

        # v2-специфичные непрерывные признаки (ratio × тело):
        #   lower_wick / body — "насколько тень больше тела?" (v2 требует ≥ 2.0)
        #   lower_wick / upper_wick — "насколько нижняя доминирует над верхней?"
        body_fe       = abs(dataframe["close"] - dataframe["open"])
        upper_wick_fe = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick_fe = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        dataframe["%-pb_v2_lower_body_ratio"] = (
            lower_wick_fe / (body_fe + 1e-9)
        ).clip(0.0, 20.0)  # v2 требует ≥ 2.0 для бычьего
        dataframe["%-pb_v2_upper_body_ratio"] = (
            upper_wick_fe / (body_fe + 1e-9)
        ).clip(0.0, 20.0)  # v2 требует ≥ 2.0 для медвежьего
        dataframe["%-pb_v2_lower_upper_ratio"] = (
            lower_wick_fe / (upper_wick_fe + 1e-9)
        ).clip(0.0, 20.0)  # v2 требует ≥ 2.0 для бычьего
        dataframe["%-pb_v2_upper_lower_ratio"] = (
            upper_wick_fe / (lower_wick_fe + 1e-9)
        ).clip(0.0, 20.0)  # v2 требует ≥ 2.0 для медвежьего

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ТАРГЕТЫ: T4 Multi-Horizon (5 горизонтов, как PPRFreqAI_v5_M_T4)
    # ═══════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        5 таргетов rolling mean return (официальный FreqAI шаблон).

        Горизонты (1h таймфрейм):
          4h  → краткосрочный разворот (4 свечи)
          8h  → полсессии (8 свечей)
          12h → полная сессия (12 свечей)
          16h → 2/3 торгового дня (16 свечей)
          20h → ~1 торговый день (20 свечей)

        Формула: close.shift(-n).rolling(n).mean() / close - 1
        Смысл: среднее движение за период, а не просто точка +N свечей.
        Стабильный тренд → большое значение, разворот после — близко к нулю.
        """
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_4h"] = (
            close.shift(-4).rolling(4).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_8h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        dataframe["&-ret_16h"] = (
            close.shift(-16).rolling(16).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        dataframe["&-ret_20h"] = (
            close.shift(-20).rolling(20).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА: пин-бар + ML T4 фильтр
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  bullish_pin + ВСЕ 5 таргетов > min_return + do_predict==1
        Short: bearish_pin + ВСЕ 5 таргетов < -min_return + do_predict==1

        Консервативная логика (все таргеты согласованы): модель должна
        уверенно предсказывать рост/падение на всех горизонтах от 4h до 20h.

        Fallback (без ML): торгуем только по паттерну для отладки.
        """
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_8h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_8h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_20h"] < -thr)
            )
            dataframe.loc[
                dataframe["bullish_pin"] & all_long & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["bearish_pin"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            # Fallback: только паттерн, без ML-фильтра
            # Используется при первом запуске пока модель обучается
            dataframe.loc[dataframe["bullish_pin"], "enter_long"]  = 1
            dataframe.loc[dataframe["bearish_pin"], "enter_short"] = 1

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ПОДТВЕРЖДЕНИЕ ВХОДА: SL от экстремумов пин-бара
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
        SL за экстремум пин-бара (pb_low для лонга, pb_high для шорта).
        Вход по close пин-бара (как в PPRFreqAI_v5_M).

        Отличие от PPR: PPR использует prev_high/prev_low (предыдущая свеча),
        пин-бар использует экстремумы сигнальной свечи (текущая свеча).
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last         = df.iloc[-1]
        entry_price  = float(last["close"])  # вход по close (лимит ≈ market)

        if side == "long":
            sl_price  = float(last["pb_low"])  * (1.0 - self.SL_OFFSET)
            risk      = entry_price - sl_price
            tp_price  = entry_price + risk * self.rr_ratio.value
        else:
            sl_price  = float(last["pb_high"]) * (1.0 + self.SL_OFFSET)
            risk      = sl_price - entry_price
            tp_price  = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        # Flash crash guard: аномально широкий SL → пропускаем
        if entry_price > 0 and abs(entry_price - sl_price) / entry_price > self.max_sl_pct.value:
            logger.info(
                f"{pair} — пропуск flash crash: SL-дистанция "
                f"{abs(entry_price - sl_price) / entry_price:.1%} > {self.max_sl_pct.value:.1%}"
            )
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
        }
        logger.info(
            "[PinBarFreqAI_v2] %s %s: entry=%.5f sl=%.5f tp=%.5f risk=%.5f",
            pair, side, entry_price, sl_price, tp_price, risk,
        )
        return True

    # ═══════════════════════════════════════════════════════════════════════
    # ПЛЕЧО
    # ═══════════════════════════════════════════════════════════════════════

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """Фиксированное плечо 2x (как PPRFreqAI_v5_M_T4_L2)."""
        return min(2.0, max_leverage)

    # ═══════════════════════════════════════════════════════════════════════
    # CUSTOM EXIT: только TP, без time_exit
    # ═══════════════════════════════════════════════════════════════════════

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        TP выход: tp_long / tp_short.
        Хард-экзит по времени (time_exit) отключён — управление временем
        будет добавлено после анализа длительностей сделок.

        Пропускает TP-проверку внутри первой 1h-свечи после входа
        (чтобы не выходить на той же свече, что и вход).
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        c = df.iloc[-1]

        if not trade.is_short:
            if float(c["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(c["low"]) <= info["tp_price"]:
                return "tp_short"

        return None

    # ═══════════════════════════════════════════════════════════════════════
    # ВЕРСИЯ
    # ═══════════════════════════════════════════════════════════════════════

    def version(self) -> str:
        return "2.0.0"
