"""
PPRFreqAI_v5_M_T4_L2_C10 — Новые признаки из YouTube research
==============================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruned features baseline, ~106 фич).

Изменения (Этап 3.1, 2026-05-05) — гипотезы из видео-разборов
(анализ 3 видео по ML-трейдингу: Kaggle XGBoost, pandas_ta, freeCodeCamp QuantFactory):

  1. Моментум закрытия (expand_basic):
     %-dist_near_close — (close - low) / (high - low)
     Где свеча закрылась относительно своего диапазона. Для бычьей свечи
     значение → 1.0 = доминирование покупателей до конца сессии (тренд продолжится).
     Для медвежьей значение → 0.0 = доминирование продавцов.

  2. Волатильность Гармана-Класса (expand_basic):
     %-garman_klass_vol — оценка дисперсии по OHLC внутри свечи.
     В отличие от ATR (сглаженный moving average диапазона), GK даёт
     точечную оценку волатильности на одной свече без отставания.
     Высокое значение + маленькое тело = скрытое перераспределение позиций.

  3. Z-score объёма (expand_basic):
     %-volume_zscore — (volume - rolling_24_mean) / rolling_24_std
     В отличие от vol_spike (volume / mean), z-score нормализован
     по СТАНДАРТНОМУ ОТКЛОНЕНИЮ → учитывает изменчивость объёма пары.
     На неликвидных альткоинах vol_spike может быть высоким при шуме.

  4. Относительность к BTC (standard, блок 10):
     %-btc_rel_ret_4h, %-btc_rel_ret_12h — (own_return - btc_return)
     Идея "Alpha-таргета": модель ищет монеты с собственным импульсом,
     не зависящим от BTC. Идеально для пробойных сетапов на альтах.
     Для BTC/USDT:USDT обе фичи = 0 (модель проигнорирует).

Ожидаемое число фич:
  expand_basic: было 5 (volume_pct, body_ratio, upper/lower_wick, hlc3_vs_close)
                стало 8 (+ dist_near_close, garman_klass_vol, volume_zscore)
                × 3 TF × 2 shift = 48 (было 30, +18)
  standard: + 2 (btc_rel_ret_4h, btc_rel_ret_12h)
  ИТОГО: ~106 → ~126 (+20)

Конфиг: config_ppr_t4_l2_c10_bt.json
  identifier = ppr_t4_l2_c10_bt1 (новый — НЕ смешивать с baseline)

ВАЖНО: BTC/USDT:USDT должен быть в pair_whitelist (есть в C5 конфиге).

Создано: 2026-05-05
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C10(PPRFreqAI_v5_M_T4_L2_C5):
    """
    C5 baseline + 4 новых класса признаков:
      - моментум закрытия (dist_near_close)
      - Garman-Klass волатильность
      - z-score объёма (нормализованный)
      - относительная доходность к BTC (4h, 12h)
    """

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND BASIC: добавляем 3 новых признака к C5 baseline
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Сначала вызываем C5.feature_engineering_expand_basic (5 фич),
        затем добавляем 3 новых:
          - dist_near_close (моментум закрытия)
          - garman_klass_vol (волатильность OHLC)
          - volume_zscore (нормализованный объём за 24 свечи)

        FreqAI расширит каждый на include_timeframes × shift = 3 × 2 = 6 фич.
        """
        # Базовые фичи C5
        dataframe = super().feature_engineering_expand_basic(
            dataframe, metadata, **kwargs
        )

        eps = 1e-9

        # ── 1. МОМЕНТУМ ЗАКРЫТИЯ ───────────────────────────────────────────
        # (close - low) / range. Для бычьей → 1.0, для медвежьей → 0.0.
        # Высокое значение = покупатели давили до закрытия (продолжение тренда).
        rng = dataframe["high"] - dataframe["low"] + eps
        dataframe["%-dist_near_close"] = (
            (dataframe["close"] - dataframe["low"]) / rng
        ).clip(0.0, 1.0)

        # ── 2. ВОЛАТИЛЬНОСТЬ ГАРМАНА-КЛАССА ────────────────────────────────
        # Точечная оценка дисперсии на OHLC одной свечи.
        # Более точна чем ATR (которое сглаженное среднее за N периодов).
        log_hl = np.log((dataframe["high"] + eps) / (dataframe["low"] + eps))
        log_co = np.log((dataframe["close"] + eps) / (dataframe["open"] + eps))
        gk_var = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
        # Защита от отрицательных значений (могут возникнуть на дожи)
        dataframe["%-garman_klass_vol"] = np.sqrt(np.maximum(gk_var, 0.0))

        # ── 3. Z-SCORE ОБЪЁМА ──────────────────────────────────────────────
        # (volume - rolling_mean) / rolling_std — нормализованный по СТД пары.
        # На неликвидных альтах vol_spike (volume/mean) шумит, а z-score
        # учитывает изменчивость → сигнал "необычного объёма" для каждой пары.
        vol = dataframe["volume"]
        vol_mean = vol.rolling(24, min_periods=5).mean()
        vol_std = vol.rolling(24, min_periods=5).std() + eps
        dataframe["%-volume_zscore"] = (
            ((vol - vol_mean) / vol_std).clip(-5.0, 5.0).fillna(0.0)
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD: блоки 1-9 от C3, + блок 10 (BTC relativity)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызывает родительский метод (блоки 1-9: время, PPR-структура, VWAP,
        Ишимоку, Кельтнер, SuperTrend, фракталы, regime, funding rate).
        Затем добавляет блок 10: относительная доходность к BTC.
        """
        if dataframe.empty:
            return dataframe

        dataframe = super().feature_engineering_standard(
            dataframe, metadata, **kwargs
        )

        # ── 10. ОТНОСИТЕЛЬНАЯ ДОХОДНОСТЬ К BTC ─────────────────────────────
        # Идея "Alpha-таргета": ловить монеты с собственным импульсом,
        # не зависящим от BTC. На бычьем рынке это outperformer-ы,
        # на медвежьем — устойчивые активы.
        #
        # Формула: own_return_Nh - btc_return_Nh (на base TF)
        # Для BTC/USDT:USDT обе фичи = 0 (модель проигнорирует).
        pair = metadata.get("pair", "")
        try:
            btc_pair = "BTC/USDT:USDT"

            if pair == btc_pair:
                dataframe["%-btc_rel_ret_4h"] = 0.0
                dataframe["%-btc_rel_ret_12h"] = 0.0
            else:
                btc_df = self.dp.get_pair_dataframe(
                    pair=btc_pair, timeframe=self.timeframe
                )

                if btc_df is None or btc_df.empty:
                    logger.warning(
                        "BTC dataframe пуст для %s — btc_rel_ret фичи = 0", pair
                    )
                    dataframe["%-btc_rel_ret_4h"] = 0.0
                    dataframe["%-btc_rel_ret_12h"] = 0.0
                else:
                    btc_df = btc_df[["date", "close"]].copy()
                    btc_df = btc_df.rename(columns={"close": "btc_close"})
                    btc_dates = pd.to_datetime(btc_df["date"])
                    if btc_dates.dt.tz is not None:
                        btc_dates = btc_dates.dt.tz_convert("UTC").dt.tz_localize(None)
                    btc_df["date"] = btc_dates
                    btc_df["btc_ret_4"] = (
                        btc_df["btc_close"].pct_change(4).fillna(0.0)
                    )
                    btc_df["btc_ret_12"] = (
                        btc_df["btc_close"].pct_change(12).fillna(0.0)
                    )

                    df_dates = pd.to_datetime(dataframe["date"])
                    if df_dates.dt.tz is not None:
                        df_dates = df_dates.dt.tz_convert("UTC").dt.tz_localize(None)

                    original_len = len(dataframe)
                    dataframe["_join_dt"] = df_dates

                    merged = pd.merge_asof(
                        dataframe.sort_values("_join_dt"),
                        btc_df[["date", "btc_ret_4", "btc_ret_12"]]
                        .rename(columns={"date": "_join_dt"})
                        .sort_values("_join_dt"),
                        on="_join_dt",
                        direction="backward",
                    )

                    # Критическая проверка: merge_asof не должен менять число строк.
                    # Если длина изменилась — откатываемся к нулям, не ломая пайплайн.
                    if len(merged) == original_len:
                        dataframe = merged.sort_values("_join_dt").reset_index(drop=True)
                        dataframe = dataframe.drop(columns=["_join_dt"], errors="ignore")
                        own_ret_4 = dataframe["close"].pct_change(4).fillna(0.0)
                        own_ret_12 = dataframe["close"].pct_change(12).fillna(0.0)
                        dataframe["%-btc_rel_ret_4h"] = (
                            own_ret_4 - dataframe["btc_ret_4"].fillna(0.0)
                        ).clip(-0.5, 0.5)
                        dataframe["%-btc_rel_ret_12h"] = (
                            own_ret_12 - dataframe["btc_ret_12"].fillna(0.0)
                        ).clip(-0.5, 0.5)
                        dataframe = dataframe.drop(
                            columns=["btc_ret_4", "btc_ret_12"], errors="ignore"
                        )
                    else:
                        logger.warning(
                            "btc_rel_ret: merge_asof изменил длину df %d→%d для %s, "
                            "используем нули",
                            original_len, len(merged), pair,
                        )
                        dataframe = dataframe.drop(
                            columns=["_join_dt"], errors="ignore"
                        )
                        dataframe["%-btc_rel_ret_4h"] = 0.0
                        dataframe["%-btc_rel_ret_12h"] = 0.0
        except Exception as e:
            logger.warning("BTC relative return ошибка для %s: %s", pair, e)
            dataframe["%-btc_rel_ret_4h"] = 0.0
            dataframe["%-btc_rel_ret_12h"] = 0.0

        return dataframe

    def version(self) -> str:
        return "C10_NEWFEATURES_1.0"
