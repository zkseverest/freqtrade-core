"""
PPRFreqAI_v5_M_T4_L2_C14 — Triple Barrier ATR-нормированный + XGBoost
======================================================================
Наследует C13 (129 фичей). Меняет постановку ML-задачи на Triple Barrier.

v2 (ATR-нормированный): пороги TP/SL задаются как N×ATR(14), а не
в % от цены. Это делает таргет нейтральным к рыночному тренду и
волатильности — модель учит PPR outcome, а не направление рынка.

Shuffle test (v1) показал: фиксированный % таргет давал anti-edge:
модель учила медвежий рынок (-1) → WR 16%. При перемешанных таргетах
результат был ЛУЧШЕ (+7% vs -67%) — классический признак перевёрнутого
сигнала из-за рыночно-зависимого таргета.

3 таргета (ATR-нормированные):
  &-tb_4h:  горизонт 4 свечи,  TP = 1.0×ATR(14), SL = 0.7×ATR(14)
  &-tb_8h:  горизонт 8 свечей, TP = 1.5×ATR(14), SL = 1.0×ATR(14)
  &-tb_12h: горизонт 12 свечей, TP = 2.0×ATR(14), SL = 1.5×ATR(14)

Вход: КОНСЕНСУС всех 3 таргетов >= +0.3 (long) или <= -0.3 (short).
Модель: XGBoostRegressorMultiTarget (float -1/0/+1 через регрессию)
Создано: 2026-05-06, v2 ATR
"""

from __future__ import annotations

import logging

import numpy as np
import talib as ta
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C13 import PPRFreqAI_v5_M_T4_L2_C13

logger = logging.getLogger(__name__)

# ATR Triple Barrier: (горизонт_свечей, tp_atr_mult, sl_atr_mult)
# Симметричные TP=SL: +1/-1 примерно поровну в нейтральном рынке.
# В трендовом один из них доминирует — это правильное поведение.
_TB_HORIZONS: list[tuple[int, float, float]] = [
    (4,   1.0, 1.0),
    (8,   1.5, 1.5),
    (12,  2.0, 2.0),
]
_ATR_PERIOD = 14


def triple_barrier_atr(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    horizon: int,
    tp_mult: float,
    sl_mult: float,
) -> np.ndarray:
    """
    Triple Barrier с ATR-нормированными порогами.

    Для свечи i:
      TP = close[i] + tp_mult × ATR[i]   (для long)
      SL = close[i] - sl_mult × ATR[i]   (для long)

    Пробой TP первым → +1.0 (long выгоден)
    Пробой SL первым → -1.0 (short выгоден)
    Ни то ни другое → 0.0 (боковик / амбивалентно)

    ATR = ATR(14) в единицах цены (не нормированный).
    Таргет нейтрален к уровню волатильности и рыночному тренду:
    в сильный тренд ATR большой → пороги масштабируются вместе с рынком.

    Последние horizon баров → NaN (нет будущего для оценки).
    FreqAI автоматически дропает NaN строки при обучении.
    """
    n = len(close)
    target = np.zeros(n, dtype=np.float32)

    for i in range(n - horizon):
        atr_i = atr[i]
        if np.isnan(atr_i) or atr_i <= 0:
            target[i] = np.nan
            continue

        tp_level = close[i] + tp_mult * atr_i
        sl_level = close[i] - sl_mult * atr_i

        for j in range(1, horizon + 1):
            bar_high = high[i + j]
            bar_low = low[i + j]
            tp_hit = bar_high >= tp_level
            sl_hit = bar_low <= sl_level

            if tp_hit and not sl_hit:
                target[i] = 1.0
                break
            if sl_hit and not tp_hit:
                target[i] = -1.0
                break
            if tp_hit and sl_hit:
                # Оба в одной свече — амбивалентно
                break

    target[n - horizon:] = np.nan
    return target


class PPRFreqAI_v5_M_T4_L2_C14(PPRFreqAI_v5_M_T4_L2_C13):
    """
    C13 фичи + ATR-нормированный Triple Barrier + XGBoost.
    Версия 2: исправлен anti-edge из v1 (фиксированный % таргет).
    """

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        close = dataframe["close"].to_numpy(dtype=np.float64)
        high = dataframe["high"].to_numpy(dtype=np.float64)
        low = dataframe["low"].to_numpy(dtype=np.float64)

        # ATR(14) в единицах цены — нормируем на масштаб рынка
        atr = ta.ATR(high, low, close, timeperiod=_ATR_PERIOD)

        for horizon, tp_mult, sl_mult in _TB_HORIZONS:
            target = triple_barrier_atr(
                close, high, low, atr, horizon, tp_mult, sl_mult
            )
            dataframe[f"&-tb_{horizon}h"] = target

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Вход через КОНСЕНСУС трёх Triple Barrier таргетов.
        Long: все три >= +0.3. Short: все три <= -0.3.
        """
        if dataframe.empty:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe

        cols = [f"&-tb_{h}h" for h, _, _ in _TB_HORIZONS]
        missing = [c for c in cols if c not in dataframe.columns]
        if missing:
            logger.warning("Predict columns missing %s — entries=0", missing)
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe

        thr = 0.3
        do_predict = dataframe.get("do_predict", 1)
        long_consensus = (
            (dataframe[cols[0]] >= thr)
            & (dataframe[cols[1]] >= thr)
            & (dataframe[cols[2]] >= thr)
            & (do_predict == 1)
        )
        short_consensus = (
            (dataframe[cols[0]] <= -thr)
            & (dataframe[cols[1]] <= -thr)
            & (dataframe[cols[2]] <= -thr)
            & (do_predict == 1)
        )

        dataframe["enter_long"] = long_consensus.astype(int)
        dataframe["enter_short"] = short_consensus.astype(int)
        dataframe.loc[long_consensus, "enter_tag"] = "tb_long"
        dataframe.loc[short_consensus, "enter_tag"] = "tb_short"

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Симметричный выход: ALL три таргета развернулись в противоположную
        сторону (строгий консенсус на выход, не один сигнал).
        Это исправляет агрессивный exit v1 который закрывал позиции на шуме.
        """
        if dataframe.empty:
            dataframe["exit_long"] = 0
            dataframe["exit_short"] = 0
            return dataframe

        cols = [f"&-tb_{h}h" for h, _, _ in _TB_HORIZONS]
        missing = [c for c in cols if c not in dataframe.columns]
        if missing:
            dataframe["exit_long"] = 0
            dataframe["exit_short"] = 0
            return dataframe

        thr = 0.3
        # Выход из long только если ВСЕ три сигнала < -thr (строгий консенсус)
        exit_long = (
            (dataframe[cols[0]] <= -thr)
            & (dataframe[cols[1]] <= -thr)
            & (dataframe[cols[2]] <= -thr)
        )
        exit_short = (
            (dataframe[cols[0]] >= thr)
            & (dataframe[cols[1]] >= thr)
            & (dataframe[cols[2]] >= thr)
        )

        dataframe["exit_long"] = exit_long.astype(int)
        dataframe["exit_short"] = exit_short.astype(int)

        return dataframe

    def version(self) -> str:
        return "C14_ATR_TRIPLE_BARRIER_2.0"
