# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

# ═══════════════════════════════════════════════════════════════════════════════
# FREQAI TEMPLATE STRATEGY — Шаблон для создания ML стратегий
# ═══════════════════════════════════════════════════════════════════════════════
#
# ВАЖНО ДЛЯ LLM-АГЕНТОВ: Этот файл содержит проверенный рабочий шаблон.
# При создании новой стратегии — РЕДАКТИРУЙ этот файл, не пиши с нуля.
# Все сигнатуры методов, имена колонок и порядок вызовов — КРИТИЧЕСКИ ВАЖНЫ.
# Изменение любой сигнатуры метода сломает FreqAI без явной ошибки.
#
# ПРОВЕРЕННЫЕ ФАКТЫ (выявлены в ходе отладки):
#   1. feature_engineering_expand_basic ДОЛЖЕН иметь параметр metadata: dict
#      Без него FreqAI молча игнорирует метод → модель обучается на 2 дефолтных фичах
#   2. populate_entry_trend ОБЯЗАН возвращать dataframe
#      Без return → AttributeError: 'NoneType' object has no attribute 'columns'
#   3. freqai.start() вызывается ПОСЛЕДНИМ в populate_indicators
#      Иначе ML колонки не будут доступны при расчёте индикаторов
#   4. Все признаки (features) ДОЛЖНЫ начинаться с "%-"
#      Иначе FreqAI не распознает их как признаки
#   5. Все цели (targets) ДОЛЖНЫ начинаться с "&s-"
#      Иначе FreqAI не распознает их как цели обучения
#   6. Предсказание модели доступно как "&s-{target_name}_pred"
#      Например: цель "&s-up_trend" → предсказание "&s-up_trend_pred"
#   7. Колонка "&s-*_pred" появляется ТОЛЬКО после freqai.start()
#      Всегда проверяй её наличие через has_ml перед использованием
#   8. minimal_roi должен быть {"0": 100} если используешь custom_exit
#      Иначе ROI будет закрывать сделки раньше твоей логики
#
# ═══════════════════════════════════════════════════════════════════════════════

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import numpy as np
from freqtrade.strategy import IStrategy, DecimalParameter, IntParameter
from freqtrade.persistence import Trade
import talib.abstract as ta
from functools import reduce


class FreqAITemplateStrategy(IStrategy):
    """
    Шаблон FreqAI стратегии на основе Аллигатора Билла Вильямса.

    Аллигатор = три сглаженные скользящие средние (SMMA):
      - Jaw   (Челюсть): SMMA(13) сдвиг 8 свечей вперёд
      - Teeth (Зубы):    SMMA(8)  сдвиг 5 свечей вперёд
      - Lips  (Губы):    SMMA(5)  сдвиг 3 свечи вперёд

    Базовая логика (без ML):
      - Лонг:  Lips > Teeth > Jaw (аллигатор открыт вверх)
      - Шорт:  Lips < Teeth < Jaw (аллигатор открыт вниз)

    ML фильтр (FreqAI):
      - Предсказывает направление цены через label_period свечей
      - Вход разрешён только если ML подтверждает направление

    ЗАМЕНИ ЭТУ СТРАТЕГИЮ на свою логику, сохранив структуру класса.
    """

    # ─── ОСНОВНЫЕ ПАРАМЕТРЫ ───────────────────────────────────────────────────
    # ВАЖНО: timeframe должен совпадать с include_timeframes в конфиге FreqAI
    # Если timeframe = '1m', то include_timeframes должен содержать '1m' или больше
    # НЕЛЬЗЯ: timeframe='5m' + include_timeframes=['1m'] → ошибка "must be smaller or equal"
    timeframe = '5m'
    can_short = True

    # ВАЖНО: minimal_roi = {"0": 100} отключает ROI-выход
    # Если используешь custom_exit — ROI должен быть отключён
    # Иначе freqtrade закроет сделку по ROI раньше твоей логики
    minimal_roi = {"0": 100}

    stoploss = -0.02
    trailing_stop = False

    # Рыночные ордера → исполнение по цене open следующей свечи
    order_types = {
        'entry': 'market',
        'exit': 'market',
        'stoploss': 'market',
        'stoploss_on_exchange': False,
    }
    order_time_in_force = {
        'entry': 'GTC',
        'exit': 'GTC',
    }

    # Количество свечей для прогрева индикаторов
    startup_candle_count = 100

    # ─── ОПТИМИЗИРУЕМЫЕ ПАРАМЕТРЫ ─────────────────────────────────────────────
    overbought_level = DecimalParameter(70.0, 90.0, default=80.0, space='buy', optimize=True)
    oversold_level = DecimalParameter(10.0, 30.0, default=20.0, space='buy', optimize=True)

    # ─── ИНДИКАТОРЫ ───────────────────────────────────────────────────────────
    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        ПОРЯДОК ВЫЗОВОВ КРИТИЧЕСКИ ВАЖЕН:
          1. Сначала рассчитываем все технические индикаторы
          2. ПОСЛЕДНИМ вызываем self.freqai.start()

        Почему freqai.start() последним?
          - freqai.start() вызывает feature_engineering_expand_basic()
          - feature_engineering_expand_basic() может использовать индикаторы из шага 1
          - Если freqai.start() вызвать раньше — индикаторы ещё не рассчитаны
        """

        # ─── Аллигатор Билла Вильямса ─────────────────────────────────────────
        dataframe['jaw']   = ta.WMA(dataframe['close'], timeperiod=13).shift(8)
        dataframe['teeth'] = ta.WMA(dataframe['close'], timeperiod=8).shift(5)
        dataframe['lips']  = ta.WMA(dataframe['close'], timeperiod=5).shift(3)

        dataframe['alligator_bull'] = (
            (dataframe['lips'] > dataframe['teeth']) &
            (dataframe['teeth'] > dataframe['jaw'])
        )
        dataframe['alligator_bear'] = (
            (dataframe['lips'] < dataframe['teeth']) &
            (dataframe['teeth'] < dataframe['jaw'])
        )
        dataframe['alligator_spread'] = dataframe['lips'] - dataframe['jaw']

        # ─── Дополнительные индикаторы ────────────────────────────────────────
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        dataframe['volume_ratio'] = dataframe['volume'] / dataframe['volume'].rolling(20).mean()

        # ─── FREQAI: ЗАПУСК ML (ВСЕГДА ПОСЛЕДНИМ!) ────────────────────────────
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ─── FREQAI: СОЗДАНИЕ ПРИЗНАКОВ ───────────────────────────────────────────
    def feature_engineering_expand_basic(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,   # ← ОБЯЗАТЕЛЬНЫЙ ПАРАМЕТР! Без него FreqAI игнорирует метод!
        **kwargs          # ← ОБЯЗАТЕЛЬНЫЙ для совместимости с будущими версиями
    ) -> pd.DataFrame:
        """
        КРИТИЧЕСКИ ВАЖНО ДЛЯ LLM-АГЕНТОВ:

        Сигнатура метода ДОЛЖНА быть именно такой:
            def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs)

        Если убрать 'metadata: dict' → FreqAI молча не вызывает метод
        → модель обучается только на 2 дефолтных фичах (%-raw_close, %-raw_volume)
        → модель бесполезна, но ошибки нет — это самый коварный баг!

        Все признаки ДОЛЖНЫ начинаться с "%-":
            dataframe['%-rsi'] = ...        ✅ правильно
            dataframe['rsi_feature'] = ...  ❌ FreqAI не увидит этот признак
        """

        dataframe['%-rsi-14']       = ta.RSI(dataframe, timeperiod=14)
        dataframe['%-mfi-14']       = ta.MFI(dataframe, timeperiod=14)
        dataframe['%-adx-14']       = ta.ADX(dataframe, timeperiod=14)
        dataframe['%-roc-10']       = ta.ROC(dataframe, timeperiod=10)

        dataframe['%-alligator_spread'] = dataframe['alligator_spread']
        dataframe['%-lips_jaw_ratio'] = (
            (dataframe['lips'] - dataframe['jaw']) / dataframe['jaw'].abs().replace(0, np.nan)
        ).fillna(0)

        atr = ta.ATR(dataframe, timeperiod=14)
        dataframe['%-atr_norm'] = (atr / dataframe['close']).fillna(0)

        sma20 = ta.SMA(dataframe['close'], timeperiod=20)
        std20 = ta.STDDEV(dataframe['close'], timeperiod=20)
        upper = sma20 + std20 * 2
        lower = sma20 - std20 * 2
        dataframe['%-bb_width'] = ((upper - lower) / sma20.replace(0, np.nan)).fillna(0)

        ema_fast = ta.EMA(dataframe, timeperiod=10)
        ema_slow = ta.EMA(dataframe, timeperiod=20)
        dataframe['%-ema_diff'] = (
            (ema_fast - ema_slow) / ema_slow.replace(0, np.nan)
        ).fillna(0)

        dataframe['%-volume_ratio'] = dataframe['volume_ratio'].fillna(1)

        dataframe['%-candle_body'] = np.where(
            (dataframe['high'] - dataframe['low']) > 0,
            np.abs(dataframe['close'] - dataframe['open']) / (dataframe['high'] - dataframe['low']),
            0
        )

        dataframe['%-hour']        = dataframe['date'].dt.hour
        dataframe['%-day_of_week'] = dataframe['date'].dt.dayofweek

        return dataframe

    # ─── FREQAI: ОПРЕДЕЛЕНИЕ ЦЕЛЕЙ ОБУЧЕНИЯ ───────────────────────────────────
    def set_freqai_targets(self, dataframe: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Определяем ЧТО предсказывает модель.

        ВАЖНО: Имя колонки цели ДОЛЖНО начинаться с "&s-"
            dataframe['&s-up_trend'] = ...   ✅ правильно
            dataframe['up_trend'] = ...      ❌ FreqAI не увидит цель

        После обучения FreqAI создаёт колонку предсказания:
            "&s-up_trend" → "&s-up_trend_pred"  (для классификации)
        """
        label_period = self.freqai_info["feature_parameters"]["label_period_candles"]
        threshold = 0.003  # 0.3% — порог значимого движения

        future_close = dataframe['close'].shift(-label_period)
        pct_change = (future_close - dataframe['close']) / dataframe['close']

        dataframe['&s-up_trend'] = np.where(
            pct_change >= threshold, 'up',
            np.where(pct_change <= -threshold, 'down', 'neutral')
        )

        return dataframe

    # ─── СИГНАЛЫ ВХОДА ────────────────────────────────────────────────────────
    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        КРИТИЧЕСКИ ВАЖНО: метод ОБЯЗАН возвращать dataframe!

        Если забыть 'return dataframe' в конце:
            → AttributeError: 'NoneType' object has no attribute 'columns'
            → Это самая частая ошибка при написании стратегий

        ML колонка "&s-up_trend_pred" появляется только если:
            1. Модель успешно обучилась
            2. freqai.start() был вызван в populate_indicators
            3. feature_engineering_expand_basic имеет правильную сигнатуру

        Всегда проверяй наличие ML колонки через has_ml!
        Без этой проверки → KeyError: '&s-up_trend_pred' при первом запуске
        """

        has_ml = (
            'do_predict' in dataframe.columns and
            '&s-up_trend_pred' in dataframe.columns
        )

        long_conditions = [
            dataframe['alligator_bull'],
            dataframe['rsi'] < self.overbought_level.value,
            dataframe['volume_ratio'] > 0.5,
        ]

        short_conditions = [
            dataframe['alligator_bear'],
            dataframe['rsi'] > self.oversold_level.value,
            dataframe['volume_ratio'] > 0.5,
        ]

        if has_ml:
            long_conditions.extend([
                dataframe['do_predict'] == 1,
                dataframe['&s-up_trend_pred'] == 'up',
            ])
            short_conditions.extend([
                dataframe['do_predict'] == 1,
                dataframe['&s-up_trend_pred'] == 'down',
                # ВАЖНО: для шорта используем 'down', НЕ 'up'!
            ])

        dataframe.loc[
            reduce(lambda x, y: x & y, long_conditions),
            ['enter_long', 'enter_tag']
        ] = [1, 'alligator_long']

        dataframe.loc[
            reduce(lambda x, y: x & y, short_conditions),
            ['enter_short', 'enter_tag']
        ] = [1, 'alligator_short']

        return dataframe  # ← ОБЯЗАТЕЛЬНО!

    # ─── СИГНАЛЫ ВЫХОДА ───────────────────────────────────────────────────────
    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """
        Базовые сигналы выхода. Основной выход — через custom_exit.
        ОБЯЗАТЕЛЬНО возвращать dataframe!
        """
        dataframe.loc[
            dataframe['alligator_bear'],
            ['exit_long', 'exit_tag']
        ] = [1, 'signal_exit_long']

        dataframe.loc[
            dataframe['alligator_bull'],
            ['exit_short', 'exit_tag']
        ] = [1, 'signal_exit_short']

        return dataframe  # ← ОБЯЗАТЕЛЬНО!

    # ─── ДИНАМИЧЕСКИЙ СТОП-ЛОСС ───────────────────────────────────────────────
    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> float:
        """
        Стоп-лосс за экстремумом свечи входа.
        Возвращает ОТРИЦАТЕЛЬНОЕ число — относительный стоп от цены входа.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)

        if dataframe.empty:
            return self.stoploss

        entry_candle = dataframe[dataframe['date'] < trade.open_date_utc]
        if entry_candle.empty:
            return self.stoploss

        entry_candle = entry_candle.iloc[-1]

        if trade.is_short:
            stop_price = entry_candle['high'] * 1.001
            sl_ratio = (stop_price - trade.open_rate) / trade.open_rate
            return max(-sl_ratio, -0.05)
        else:
            stop_price = entry_candle['low'] * 0.999
            sl_ratio = (trade.open_rate - stop_price) / trade.open_rate
            return max(-sl_ratio, -0.05)

    # ─── КАСТОМНЫЙ ВЫХОД ──────────────────────────────────────────────────────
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
        Тейк-профит = риск * 2 (соотношение 1:2).
        Временной стоп: выход через 15 минут.

        ВАЖНО: minimal_roi = {"0": 100} чтобы этот метод работал.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)

        if dataframe.empty:
            return None

        entry_candle = dataframe[dataframe['date'] < trade.open_date_utc]
        if entry_candle.empty:
            return None

        entry_candle = entry_candle.iloc[-1]
        entry_price = trade.open_rate

        if trade.is_short:
            stop_price = entry_candle['high'] * 1.001
            risk = stop_price - entry_price
            take_profit = entry_price - risk * 2
            if current_rate <= take_profit:
                return 'take_profit'
        else:
            stop_price = entry_candle['low'] * 0.999
            risk = entry_price - stop_price
            take_profit = entry_price + risk * 2
            if current_rate >= take_profit:
                return 'take_profit'

        trade_duration_minutes = (current_time - trade.open_date_utc).total_seconds() / 60
        if trade_duration_minutes >= 15:
            return 'time_stop'

        return None


# ═══════════════════════════════════════════════════════════════════════════════
# КОНФИГ FreqAI (freqai секция в config.json)
# ═══════════════════════════════════════════════════════════════════════════════
#
# {
#     "freqai": {
#         "enabled": true,
#         "purge_old_models": true,
#         "train_period_days": 30,
#         "backtest_period_days": 7,
#         "live_retrain_hours": 0,
#         "identifier": "alligator_v1",
#         "feature_parameters": {
#             "include_timeframes": ["5m"],
#             "include_corr_pairlist": [],
#             "label_period_candles": 12,
#             "include_shifted_candles": 2,
#             "indicator_periods_candles": [1],
#             "DI_threshold": 0
#         },
#         "data_split_parameters": {
#             "test_size": 0.33,
#             "random_state": 42
#         },
#         "model_training_parameters": {
#             "n_estimators": 200,
#             "learning_rate": 0.05,
#             "max_depth": 4,
#             "min_child_samples": 20
#         }
#     }
# }
#
# ⚠️ ВАЖНО: include_timeframes >= timeframe стратегии
#   Стратегия 1m → include_timeframes: ["1m"] или ["1m", "5m"]
#   Стратегия 5m → include_timeframes: ["5m"] или ["5m", "15m"]
#   НЕЛЬЗЯ: стратегия 5m + include_timeframes: ["1m"] → ошибка запуска
#
# ═══════════════════════════════════════════════════════════════════════════════
# ЧЕКЛИСТ ПЕРЕД ЗАПУСКОМ
# ═══════════════════════════════════════════════════════════════════════════════
#
# □ feature_engineering_expand_basic имеет параметр metadata: dict
# □ Все признаки начинаются с "%-"
# □ Все цели начинаются с "&s-"
# □ freqai.start() вызывается ПОСЛЕДНИМ в populate_indicators
# □ populate_entry_trend возвращает dataframe
# □ populate_exit_trend возвращает dataframe
# □ has_ml проверка перед использованием &s-*_pred
# □ Для шорта: &s-*_pred == 'down' (не 'up'!)
# □ minimal_roi = {"0": 100} если используется custom_exit
# □ include_timeframes >= timeframe стратегии
# □ Быстрый тест: python -c "from strategies.FreqAITemplateStrategy import FreqAITemplateStrategy; print('OK')"
# □ Короткий бэктест: --timerange 3 дня перед полным тестом
#
# ═══════════════════════════════════════════════════════════════════════════════
