"""
DUMP-подкласс v18_fi для A/B «ценность ML-гейта» (Inversion Research §Ф4).

Единственное отличие от боевого v18_fi: в populate_entry_trend после обычной логики
выгружает per-bar предсказание модели + маски паттерна в feather на пару. Торговая логика
НЕ меняется (super() вызывается как есть). Оффлайн по этим предсказаниям считаем 3 популяции:
  NOGATE (все ppr-бары) / ML-HIGH (fwd_sharpe>thr = боты) / ML-LOW (fwd_sharpe<=thr = боты пропускают).
"""
from __future__ import annotations

import logging
import os

import pandas as pd
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi

logger = logging.getLogger(__name__)
DUMP_DIR = "/freqtrade/user_data/backtest_results/preds_v18fi"


class PPRFreqAI_1h_ATR_v18_fi_DUMP(PPRFreqAI_1h_ATR_v18_fi):
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = super().populate_entry_trend(dataframe, metadata)
        try:
            os.makedirs(DUMP_DIR, exist_ok=True)
            cols = [c for c in ["date", "ppr_long", "ppr_short", "&-fwd_sharpe", "do_predict"]
                    if c in df.columns]
            if "date" in cols and "&-fwd_sharpe" in cols:
                pair = metadata["pair"].replace("/", "_").replace(":", "_")
                out = df[cols].reset_index(drop=True).copy()
                out.to_feather(f"{DUMP_DIR}/{pair}.feather")
                logger.info(f"[DUMP] {pair}: {len(out)} rows, cols={cols}")
            else:
                logger.warning(f"[DUMP] {metadata.get('pair')}: нет колонок предсказания, cols={list(df.columns)[:20]}")
        except Exception as e:
            logger.warning(f"[DUMP] fail {metadata.get('pair')}: {e}")
        return df
