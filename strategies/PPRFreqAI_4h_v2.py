"""
PPRFreqAI_4h_v2 — PPR 4h + XGBoost Phase 1 Iteration 2
========================================================
Отличия от v1: таргет &-ret_8h вместо &-ret_6h.

Гипотеза: горизонт 32h (8 × 4h) лучше соответствует жизни PPR-сделки на 4h.
Паттерн PPR на 4h — тело сигнальной свечи закрылось за high/low предыдущей.
Типичное движение после PPR на 4h = 1–2 дня (6–12 свечей).
Горизонт 24h (6 свечей) может быть слишком коротким — модель видит
только первое движение, не захватывая полный ход сделки.

Конфиг: config_ppr_4h_v2.json (identifier = ppr_4h_v2)
"""

from __future__ import annotations

from pandas import DataFrame

from PPRFreqAI_4h_v1 import PPRFreqAI_4h_v1


class PPRFreqAI_4h_v2(PPRFreqAI_4h_v1):
    """Итерация 2: таргет &-ret_8h (горизонт 32h = 8 × 4h свечей)."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        &-ret_8h = rolling_mean(8) / close − 1
        Горизонт: 8 × 4h = 32h. label_period_candles = 8 в конфиге.
        """
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_8h"] = (
            close.shift(-8).rolling(8).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        return dataframe

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """PPR паттерн + ML фильтр по таргету &-ret_8h."""
        has_ml = (
            "&-ret_8h" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-ret_8h"] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-ret_8h"] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def version(self) -> str:
        return "4h_v2_1.0"
