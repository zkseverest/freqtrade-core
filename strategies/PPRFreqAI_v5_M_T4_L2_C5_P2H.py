"""
PPRFreqAI_v5_M_T4_L2_C5_P2H — PPR паттерн на 2h, ML модель на 1h
==================================================================
Базовая: PPRFreqAI_v5_M_T4_L2_C5 (pruned features, P4 hparams baseline).

Идея: PPR паттерн собирается из 1h свечей в 2h агрегаты, что даёт более
надёжные структурные сигналы разворота. ML модель и признаки — без изменений
(1h/4h/1d), identifier не меняется → прямое сравнение с baseline.

2h свечка собирается из 2 × 1h:
  open  = open первой 1h свечи
  high  = max(high_1h, high_2h)
  low   = min(low_1h, low_2h)
  close = close второй 1h свечи (последней в окне)

Сигнал виден на 1h барах ПОСЛЕ закрытия 2h окна (нет lookahead):
  resample("2h", closed="left", label="right") → метка = время закрытия окна
  merge_asof(direction="backward") → сигнал доступен с бара label_time

SL/TP от 2h структуры: prev_low_2h (лонг) / prev_high_2h (шорт).

Конфиг: config_ppr_t4_l2_c5_bt.json (без изменений — прямое сравнение).
Identifier: ppr_c5_p4_bt1 (без переобучения).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import pandas as pd
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)


class PPRFreqAI_v5_M_T4_L2_C5_P2H(PPRFreqAI_v5_M_T4_L2_C5):
    """
    C5 baseline + PPR паттерн, собранный на 2h свечах из 1h данных.

    ML фильтр работает на 1h признаках (без изменений).
    SL/TP — от 2h структуры паттерна.
    """

    # ═══════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ: добавляем 2h PPR поверх стандартных
    # ═══════════════════════════════════════════════════════════════════════

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        1. Вызываем super() → 1h PPR + freqai.start() + 1h индикаторы.
        2. Ресэмплируем 1h → 2h, детектируем PPR на 2h.
        3. Мёрджим 2h сигналы обратно на 1h без lookahead.
        """
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe

        # ── Ресэмпл 1h → 2h ─────────────────────────────────────────────
        # closed="left", label="right": окно [00:00,02:00) → метка 02:00
        # Сигнал виден на 1h барах начиная с 02:00 (после закрытия окна).
        df_2h = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("2h", closed="left", label="right")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )

        # ── PPR паттерн на 2h (те же условия v5) ────────────────────────
        df_2h["prev_high_2h"]  = df_2h["high"].shift(1)
        df_2h["prev_low_2h"]   = df_2h["low"].shift(1)
        df_2h["prev_open_2h"]  = df_2h["open"].shift(1)
        df_2h["prev_close_2h"] = df_2h["close"].shift(1)
        df_2h["prev2_high_2h"] = df_2h["high"].shift(2)
        df_2h["prev2_low_2h"]  = df_2h["low"].shift(2)

        # Бычий PPR на 2h
        df_2h["ppr_long_2h"] = (
            (df_2h["prev_close_2h"] < df_2h["prev_open_2h"])    # C1 медвежья
            & (df_2h["prev_low_2h"]  < df_2h["prev2_low_2h"])   # C1: новый min
            & (df_2h["close"]        > df_2h["open"])            # C2 бычья
            & (df_2h["close"]        > df_2h["prev_high_2h"])    # C2 > high(C1)
            & (df_2h["low"]          >= df_2h["prev_low_2h"])    # C2 low ≥ low(C1)
        )

        # Медвежий PPR на 2h
        df_2h["ppr_short_2h"] = (
            (df_2h["prev_close_2h"] > df_2h["prev_open_2h"])    # C1 бычья
            & (df_2h["prev_high_2h"] > df_2h["prev2_high_2h"])  # C1: новый max
            & (df_2h["close"]        < df_2h["open"])            # C2 медвежья
            & (df_2h["close"]        < df_2h["prev_low_2h"])     # C2 < low(C1)
            & (df_2h["high"]         <= df_2h["prev_high_2h"])   # C2 high ≤ high(C1)
        )

        # ── Мёрдж 2h сигналов на 1h без lookahead ───────────────────────
        merge_cols = ["date", "ppr_long_2h", "ppr_short_2h",
                      "prev_low_2h", "prev_high_2h"]
        dataframe = pd.merge_asof(
            dataframe.sort_values("date"),
            df_2h[merge_cols].sort_values("date"),
            on="date",
            direction="backward",
        )
        dataframe = dataframe.sort_values("date").reset_index(drop=True)

        # Заполняем NaN (первые бары до первой 2h свечи) → нет сигнала
        dataframe["ppr_long_2h"]  = dataframe["ppr_long_2h"].fillna(False)
        dataframe["ppr_short_2h"] = dataframe["ppr_short_2h"].fillna(False)
        dataframe["prev_low_2h"]  = dataframe["prev_low_2h"].fillna(0.0)
        dataframe["prev_high_2h"] = dataframe["prev_high_2h"].fillna(0.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # ENTRY: заменяем ppr_long → ppr_long_2h, ppr_short → ppr_short_2h
    # ═══════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Те же ML условия (3 таргета > min_return + do_predict==1),
        но паттерн — 2h вместо 1h.
        """
        targets = ["&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_20h"] < -thr)
            )
            dataframe.loc[
                dataframe["ppr_long_2h"] & all_long & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short_2h"] & all_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long_2h"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short_2h"], "enter_short"] = 1

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════
    # CONFIRM TRADE ENTRY: SL/TP от 2h структуры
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
        Вход по close(C2_1h) — как в baseline.
        SL: за prev_low_2h (лонг) / prev_high_2h (шорт) — 2h структура.
        TP: entry ± risk × rr_ratio (без изменений).
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last = df.iloc[-1]
        entry_price = float(last["close"])

        if side == "long":
            sl_price = float(last["prev_low_2h"]) * (1.0 - self.SL_OFFSET)
            if sl_price <= 0:
                return False
            risk = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            sl_price = float(last["prev_high_2h"]) * (1.0 + self.SL_OFFSET)
            if sl_price <= 0:
                return False
            risk = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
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
            "[P2H] %s %s: entry=%.5f sl=%.5f tp=%.5f risk=%.5f (2h structure)",
            pair, side, entry_price, sl_price, tp_price, risk,
        )
        return True

    def version(self) -> str:
        return "C5_P2H_1.0"
