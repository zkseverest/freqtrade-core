"""
PinBarFreqAI v0_5 — Multi-target consensus + признаки п.4/п.5
=============================================================

Базовая: PinBarFreqAI_v0_1 (двухфазный Supertrend выход).

Изменения:
- ФИЛЬТР (п.3): ужесточённый consensus по ближним горизонтам.
  Текущая v0_1 требует ВСЕ 5 таргетов > thr.
  v0_5 дополнительно требует ближние горизонты (4h, 8h) выше повышенного
  порога (thr * consensus_factor). Логика: если модель уверена в первых
  двух горизонтах — цена СРАЗУ пойдёт в нужную сторону → меньше 0-4h SL.

  consensus_factor = 2.0 (default): ret_4h > 2*thr, ret_8h > 2*thr.
  Плюс: из дальних горизонтов достаточно 2 из 3 (не все 3).

- ФИЧА (п.4): %-pb_momentum_align — совпадает ли 3h-импульс с направлением
  пинбара. +1 = попутный, -1 = встречный.

- ФИЧА (п.5): %-market_structure_bull — структура рынка (HH/HL vs LL/LH).
  +1 = восходящая, -1 = нисходящая, 0 = боковик.

Таргеты: без изменений (как v0_1 — 5 горизонтов ret_4h..ret_20h).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.strategy import DecimalParameter

from PinBarFreqAI_v0_1 import PinBarFreqAI_v0_1

logger = logging.getLogger(__name__)


class PinBarFreqAI_v0_5(PinBarFreqAI_v0_1):
    """
    v0_1 + ужесточённый near-term consensus + признаки п.4 и п.5.

    Ключевая идея: ближние горизонты (4h, 8h) должны предсказывать
    ЗНАЧИТЕЛЬНЫЙ возврат (выше обычного порога). Это означает что модель
    «уверена» в немедленном движении цены — ключевой фактор WR в 0-4h.
    """

    # ── Мультипликатор для ближних горизонтов ─────────────────────────────
    # consensus_factor: во сколько раз строже порог для ret_4h, ret_8h.
    # default 2.0 = ret_4h > 2 * min_return (e.g. > 0.004 если thr=0.002)
    # optimize: от 1.5 (чуть строже) до 3.0 (очень строго)
    consensus_factor = DecimalParameter(1.5, 3.0, default=2.0, space="buy", optimize=True)

    # ═══════════════════════════════════════════════════════════════════════
    # ФИЧИ: п.4 + п.5
    # ═══════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Добавляем %-pb_momentum_align (п.4) и %-market_structure_bull (п.5)."""
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        # ── п.4: направленный моментум относительно пинбара ──────────────
        roc_3h = (close / (close.shift(3) + 1e-9) - 1).clip(-0.10, 0.10)

        is_bull = dataframe.get("bullish_pin", pd.Series(False, index=dataframe.index))
        is_bear = dataframe.get("bearish_pin", pd.Series(False, index=dataframe.index))

        aligned = np.where(
            is_bull.values.astype(bool),
            np.sign(roc_3h.values),
            np.where(is_bear.values.astype(bool), -np.sign(roc_3h.values), 0.0),
        )
        dataframe["%-pb_momentum_align"] = aligned.astype(float)

        # ── п.5: структура рынка (HH/HL vs LL/LH) ────────────────────────
        roll_high = high.shift(1).rolling(4, min_periods=2).max()
        roll_low  = low.shift(1).rolling(4, min_periods=2).min()

        hh = (high > roll_high).astype(float)
        hl = (low  > roll_low ).astype(float)
        ll = (low  < roll_low ).astype(float)
        lh = (high < roll_high).astype(float)

        dataframe["%-market_structure_bull"] = (
            (hh + hl - ll - lh) / 2.0
        ).clip(-1.0, 1.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА: ужесточённый consensus
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Логика v0_5: ближние горизонты (4h, 8h) с повышенным порогом (×factor),
        дальние (12h, 16h, 20h) — достаточно 2 из 3.

        Вместо «все 5 > thr» применяем «первые 2 > thr×factor, и 2 из 3 дальних > thr».
        Это отсекает «слабые» сигналы где первые часы непредсказуемы.
        """
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml  = (all(t in dataframe.columns for t in targets)
                   and "do_predict" in dataframe.columns)

        thr    = float(self.min_return.value)
        factor = float(self.consensus_factor.value)
        thr_near = thr * factor  # повышенный порог для 4h и 8h

        if has_ml:
            # Ближние горизонты: должны быть выше thr * consensus_factor
            near_long  = (dataframe["&-ret_4h"] > thr_near) & (dataframe["&-ret_8h"] > thr_near)
            near_short = (dataframe["&-ret_4h"] < -thr_near) & (dataframe["&-ret_8h"] < -thr_near)

            # Дальние горизонты: достаточно 2 из 3
            far_long_count = (
                (dataframe["&-ret_12h"] > thr).astype(int)
                + (dataframe["&-ret_16h"] > thr).astype(int)
                + (dataframe["&-ret_20h"] > thr).astype(int)
            )
            far_short_count = (
                (dataframe["&-ret_12h"] < -thr).astype(int)
                + (dataframe["&-ret_16h"] < -thr).astype(int)
                + (dataframe["&-ret_20h"] < -thr).astype(int)
            )

            all_long  = near_long  & (far_long_count  >= 2)
            all_short = near_short & (far_short_count >= 2)

            dataframe.loc[
                dataframe["bullish_pin"] & all_long  & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["bearish_pin"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["bullish_pin"], "enter_long"]  = 1
            dataframe.loc[dataframe["bearish_pin"], "enter_short"] = 1

        return dataframe

    def version(self) -> str:
        return "0.5.0"
