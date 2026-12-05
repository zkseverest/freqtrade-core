"""
PPRFreqAI_4h_v6 — Phase 2 Multi-Target
=========================================
Наследует PPRFreqAI_4h_v1 (те же фичи ~79, та же модель XGBoost, n_estimators=300).
Изменение: 3 таргета вместо 1 → консенсус согласованных предсказаний.

Таргеты:
  &-ret_6h  — горизонт 6  × 4h = 24h (как v1)
  &-ret_12h — горизонт 12 × 4h = 48h (2 дня)
  &-ret_24h — горизонт 24 × 4h = 96h (4 дня)

Вход: ВСЕ 3 таргета согласованы по направлению одновременно.
Гипотеза: консенсус 3 горизонтов = более стабильный сигнал vs 1 таргет.

Конфиг: config_ppr_4h_v6.json (identifier = ppr_4h_v6, label_period_candles = 24)
"""

from __future__ import annotations

from pandas import DataFrame

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1


class PPRFreqAI_4h_v6(PPRFreqAI_4h_v1):
    """Phase 2: 3 таргета (24h/48h/96h), консенсус для входа."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        close = dataframe["close"]
        eps = 1e-9

        # &-ret_6h: горизонт 6 × 4h = 24h (как v1)
        dataframe["&-ret_6h"] = (
            close.shift(-6).rolling(6).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        # &-ret_12h: горизонт 12 × 4h = 48h (2 дня)
        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        # &-ret_24h: горизонт 24 × 4h = 96h (4 дня)
        dataframe["&-ret_24h"] = (
            close.shift(-24).rolling(24).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Консенсус 3 таргетов: вход когда ВСЕ согласованы по направлению."""
        targets = ["&-ret_6h", "&-ret_12h", "&-ret_24h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_6h"] > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_24h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_6h"] < -thr)
                & (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_24h"] < -thr)
            )
            dataframe.loc[
                dataframe["ppr_long"] & all_long & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def version(self) -> str:
        return "4h_v6_1.0"
