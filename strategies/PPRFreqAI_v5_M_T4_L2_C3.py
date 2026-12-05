"""
PPRFreqAI_v5_M_T4_L2_C3 — Добавлены funding rate фичи
=======================================================
Наследует PPRFreqAI_v5_M_T4_L2_C2 (3 таргета + %-regime).

Изменения (Этап 2.2 плана улучшений, 2026-04-30):

  Funding rate фичи (Binance perpetual futures):
    Данные: CandleType.FUNDING_RATE, 1h файл (8h частота — 3 раза в сутки)
    %-funding_rate   — сырой funding rate (сдвинут на 1 для защиты от lookahead)
    %-funding_z_30d  — z-score относительно rolling 30d (90 × 8h баров)
    %-funding_cum_3d — накопленный за 3 дня (9 × 8h баров)

  Обоснование:
    Funding rate = прямой сигнал позиционирования рынка:
    > 0 → лонги платят шортам → рынок перекуплен → вероятнее разворот вниз
    < 0 → шорты платят лонгам → рынок перепродан → вероятнее разворот вверх
    Этот сигнал не является производной от OHLCV цены → независимая информация.

Конфиг: config_ppr_t4_l2_c3_bt.json
  identifier = ppr_t4_l2_c3_bt1
  Остальные параметры: train_period=45d, include_timeframes=["1h","4h","1d"]
"""

from __future__ import annotations

import logging

import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C2 import PPRFreqAI_v5_M_T4_L2_C2

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C3(PPRFreqAI_v5_M_T4_L2_C2):
    """
    PPR x10 — чистая + 3T + regime + funding rate.

    Изменения vs PPRFreqAI_v5_M_T4_L2_C2:
      - feature_engineering_standard: добавлен блок 9 (funding rate)
      - 3 новых фичи: %-funding_rate, %-funding_z_30d, %-funding_cum_3d
      - Фичей: 173 → 176
    """

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD: наследуем блоки 1-8 + добавляем funding
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызывает родительский метод (блоки 1-8), затем добавляет блок 9:
        funding rate из Binance perpetual futures (8h частота).
        """
        if dataframe.empty:
            return dataframe

        # Блоки 1-8 из PPRFreqAI_v5_M_T4_L2_C2
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        # ── 9. FUNDING RATE ───────────────────────────────────────────────────
        # Binance perpetual: funding выплачивается 3 раза в сутки (00/08/16 UTC)
        # Данные хранятся в CandleType.FUNDING_RATE, timeframe="1h"
        # shift(1) обязателен — иначе lookahead (funding известен только после выплаты)
        try:
            from freqtrade.enums import CandleType

            pair = metadata.get("pair", "")
            funding_df = self.dp.get_pair_dataframe(
                pair=pair,
                timeframe=self.timeframe,
                candle_type=CandleType.FUNDING_RATE,
            )

            if funding_df is not None and not funding_df.empty:
                funding_df = funding_df[["date", "open"]].copy()
                funding_df = funding_df.rename(columns={"open": "funding_rate"})
                funding_df["date"] = pd.to_datetime(
                    funding_df["date"]
                ).dt.tz_localize(None)

                # shift(1) — используем предыдущее значение, не текущее
                funding_df["funding_rate"] = funding_df["funding_rate"].shift(1)

                dataframe["date_tmp"] = pd.to_datetime(
                    dataframe["date"]
                ).dt.tz_localize(None)

                dataframe = pd.merge_asof(
                    dataframe.sort_values("date_tmp"),
                    funding_df.sort_values("date").rename(
                        columns={"date": "date_tmp"}
                    ),
                    on="date_tmp",
                    direction="backward",
                )
                dataframe = dataframe.sort_values("date_tmp").reset_index(drop=True)
                dataframe = dataframe.drop(columns=["date_tmp"])

                fr = dataframe["funding_rate"].fillna(0.0)

                dataframe["%-funding_rate"]   = fr
                # Z-score: отклонение от 30d скользящего среднего
                # 90 = 30 дней × 3 выплаты в день
                roll_mean = fr.rolling(90, min_periods=10).mean()
                roll_std  = fr.rolling(90, min_periods=10).std() + 1e-12
                dataframe["%-funding_z_30d"]  = ((fr - roll_mean) / roll_std).clip(-5.0, 5.0)
                # Накопленный за 3 дня (9 = 3 дня × 3 выплаты в день)
                dataframe["%-funding_cum_3d"] = fr.rolling(9, min_periods=1).sum()

            else:
                # Данных нет — нулевые фичи, модель их проигнорирует
                logger.warning(f"Funding rate данные недоступны для {pair}")
                dataframe["%-funding_rate"]   = 0.0
                dataframe["%-funding_z_30d"]  = 0.0
                dataframe["%-funding_cum_3d"] = 0.0

        except Exception as e:
            logger.warning(f"Funding rate ошибка: {e}")
            dataframe["%-funding_rate"]   = 0.0
            dataframe["%-funding_z_30d"]  = 0.0
            dataframe["%-funding_cum_3d"] = 0.0

        return dataframe
