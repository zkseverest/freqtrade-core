"""
PPRFreqAI_1h_ATR_v19_estest — Тест Early Stopping с abs_return таргетом
=========================================================================

Цель: доказать что ES работает в FreqAI при правильно выбранном таргете.

Проблема fwd_sharpe + ES:
  RMSE для Sharpe минимальна при предсказаниях ≈ 0 (большинство Sharpe-значений
  около 0). ES на раунде ~12 восстанавливает «нулевую» модель → 1 сделка.

Решение — abs_return таргет:
  |log(close_future / close_now)| / ATR_norm — абсолютное движение, нормированное
  на волатильность. Всегда ПОЛОЖИТЕЛЬНОЕ (не может быть ~0 на реальных данных).
  Среднее значение ≈ 1-3 ATR. Предсказывать 0 → RMSE = sqrt(mean²+std²) >> RMSE_оптимум.
  Поэтому модель ВЫНУЖДЕНА учиться и RMSE значительно улучшается по мере обучения.
  ES сработает на реальном «плато» (~раунд 150-350), а не на раунде ~12.

НЕ для торговли — только для проверки ES. Стратегия не оптимизирована.
"""
from __future__ import annotations

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi


class PPRFreqAI_1h_ATR_v19_estest(PPRFreqAI_1h_ATR_v18_fi):
    """ES-тест стратегия: abs_return таргет + ES 100 раундов."""

    # Отключаем TP и Sharpe таргеты родителя
    use_tp_target: bool = False
    use_sharpe_target: bool = False

    # Порог предсказания: ожидаемое движение > 0.3 ATR
    _abs_ret_thr: float = 0.3

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Таргет = |log(close.shift(-N) / close)| / (ATR14 / close)

        Интерпретация: сколько ATR пройдёт цена за следующие N баров.
        Например, 1.5 = «цена сдвинется на 1.5 среднего диапазона».
        Этот таргет НЕЛЬЗЯ «обнулить» для минимизации RMSE — среднее значение ~1.5,
        а предсказание 0 даёт RMSE = sqrt(mean²+std²) ≈ sqrt(1.5²+1.0²) ≈ 1.8.
        Модель реально учится → RMSE снижается → ES срабатывает на правильном раунде.
        """
        N = self.freqai_info.get("label_period_candles", 24)

        future_close = dataframe["close"].shift(-N)
        abs_log_ret = np.abs(np.log(future_close / dataframe["close"]))

        # ATR-нормировка: убирает ценовой масштаб (BTC vs AAVE)
        atr = ta.ATR(dataframe["high"], dataframe["low"], dataframe["close"], timeperiod=14)
        atr_norm = (atr / dataframe["close"]).clip(lower=1e-8)

        # Clip 5 ATR: убрать экстремальные flash-crash значения
        dataframe["&-abs_return"] = (
            (abs_log_ret / atr_norm).clip(upper=5.0).astype("float32")
        )
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Вход: PPR-паттерн + предсказанная abs_return > _abs_ret_thr.
        Логика: 'PPR указывает направление, ML фильтрует по ожидаемой силе движения'.
        """
        t_abs = "&-abs_return"

        if t_abs not in dataframe.columns or "do_predict" not in dataframe.columns:
            # Нет ML предсказания → fallback на чистый PPR
            dataframe.loc[dataframe["ppr_long"] == 1, "enter_long"] = 1
            dataframe.loc[dataframe["ppr_short"] == 1, "enter_short"] = 1
            return dataframe

        base = (dataframe["do_predict"] == 1) & (dataframe[t_abs] > self._abs_ret_thr)
        dataframe.loc[base & (dataframe["ppr_long"] == 1), "enter_long"] = 1
        dataframe.loc[base & (dataframe["ppr_short"] == 1), "enter_short"] = 1
        return dataframe
