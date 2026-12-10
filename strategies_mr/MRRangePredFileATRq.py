"""
MRRangePredFileATRq — MR-Range v5 (бриф `agent/factory/briefs/MR_Range_ML_2026-10.md` §12.2 п. 3 в): ML-гейт по предсказаниям из файла
(`MRRangePredFile`, одна модель на все пары) И правило ATR % (`MRRangeATRq`, порог по паре или по портфелю из файла событий стенда) одновременно.

Журнал: `user-data-ai/strategies/MR_Range_ML_Research.md`. Наследует `MRRangePredFile` (md5 7dcd8eb6, не тронут); код порога ATR % — тот же, что у
`MRRangeATRq` (`mr_gate.event_threshold` / `mr_gate.portfolio_threshold`, ATR14 / close сигнального бара СТРОГО выше порога), без live-режима.
Семантика = стенд `mr_stand.chain_node` с осями ml и atrq одновременно: сигнал правил проходит, если прошёл ML-гейт И фильтр ATR %; события
порога ATR % — сигналы правил по всей загруженной истории без ML и без `trade_from`.

    "mr": {..., "ml": {...как у MRRangePredFile...}, "atrq": {"kind": "portfolio", "q": 0.4, "w": 100, "min": 10, "events": "<файл стенда>"}}

Регрессии (обязательны, бриф §12.2 п. 3 в): `atrq` off / нет → поведение `MRRangePredFile` бит-в-бит (вызов родителя без изменений);
`ml.gate` = "off" → ML-гейт и файл предсказаний не используются, поведение `MRRangeATRq` (порог из файла / по паре) бит-в-бит.
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Dict

import numpy as np
import pandas as pd
from pandas import DataFrame

for _p in ("/home/dev/trade", "/home/dev/trade/analytics", "/freqtrade", "/freqtrade/user_data/strategies_mr", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)

from MRRangeBaseline import MRRangeBaseline  # noqa: E402
from MRRangePredFile import MRRangePredFile  # noqa: E402
from analytics.signals import mr_gate  # noqa: E402

logger = logging.getLogger(__name__)


class MRRangePredFileATRq(MRRangePredFile):
    """Правила MR-Range + ML-гейт по предсказаниям из файла + фильтр «ATR % выше скользящего перцентиля событий»."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        aq: Dict = dict(self.mr.get("atrq", {}) or {})
        self.aq_kind: str = str(aq.get("kind", "off"))
        self.aq_q: float = float(aq.get("q", 0.4))
        self.aq_w: int = int(aq.get("w", 30 if self.aq_kind == "pair" else 100))
        self.aq_min: int = int(aq.get("min", 10))
        self.aq_events: str = str(aq.get("events", "") or "")
        self._aq_cache: Dict = {}
        if self.aq_kind not in ("off", "pair", "portfolio"):
            raise ValueError(f"mr.atrq.kind {self.aq_kind}")
        if self.aq_kind == "portfolio" and not (self.aq_events and os.path.exists(self.aq_events)):
            raise ValueError(f"mr.atrq: порог по портфелю — только из файла событий стенда (нет файла {self.aq_events})")

    def _aq_threshold(self, dates: pd.Series) -> np.ndarray:
        """Порог ATR % по портфелю на барах кадра из файла событий стенда (код `MRRangeATRq._pf_threshold`)."""
        if "thr" not in self._aq_cache:
            ev = pd.read_feather(self.aq_events)
            self._aq_cache["thr"] = mr_gate.portfolio_threshold(ev["t"].to_numpy(), ev["natr"].to_numpy(dtype=float), self.aq_q, self.aq_w,
                                                                self.aq_min)
        ut, thr = self._aq_cache["thr"]
        bt = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).asi8
        out = np.full(len(bt), np.nan)
        if len(ut):
            pos = np.clip(np.searchsorted(ut, bt), 0, len(ut) - 1)
            hit = ut[pos] == bt
            out[hit] = thr[pos[hit]]
        return out

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.ml_gate == "off":                         # без ML: индикаторы базы (как MRRangeATRq), файл предсказаний не читается
            return MRRangeBaseline.populate_indicators(self, dataframe, metadata)
        return super().populate_indicators(dataframe, metadata)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.aq_kind == "off":
            return super().populate_entry_trend(dataframe, metadata)      # = MRRangePredFile бит-в-бит
        if dataframe.empty:
            return MRRangeBaseline.populate_entry_trend(self, dataframe, metadata)
        trade_from = self.mr.get("trade_from")
        self.mr["trade_from"] = None                     # события порогов — сигналы на всей загруженной истории; окно — ниже
        try:
            if self.aq_kind == "pair" or self.ml_gate == "off":
                base = MRRangeBaseline.populate_entry_trend(self, dataframe.copy(), metadata)
                ev_l = base["enter_long"].to_numpy() == 1
                ev_s = base["enter_short"].to_numpy() == 1
            if self.ml_gate == "off":
                dataframe = base
            else:
                dataframe = super().populate_entry_trend(dataframe, metadata)   # правила + ML-гейт (окна нет: trade_from = None)
        finally:
            self.mr["trade_from"] = trade_from
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = (dataframe["atr14"] / dataframe["close"]).to_numpy(dtype=float)
        if self.aq_kind == "pair":
            thr = mr_gate.event_threshold(sc, ev_l | ev_s, self.aq_q, self.aq_w, self.aq_min)
        else:
            thr = self._aq_threshold(dataframe["date"])
        with np.errstate(invalid="ignore"):
            ok = sc > thr
        if trade_from:
            ok &= (dataframe["date"] >= pd.Timestamp(trade_from, tz="UTC")).to_numpy()
        el = dataframe["enter_long"].to_numpy() == 1
        es = dataframe["enter_short"].to_numpy() == 1
        n_before = int((el | es).sum())
        dataframe.loc[~(el & ok), "enter_long"] = 0      # та же запись, что у MRRangeATRq (~(ev & ok))
        dataframe.loc[~(es & ok), "enter_short"] = 0
        drop = ~((dataframe["enter_long"] == 1) | (dataframe["enter_short"] == 1))
        if "enter_tag" in dataframe.columns:
            dataframe.loc[drop, "enter_tag"] = None
        logger.info(f"MR-PFAQ {metadata.get('pair')}: гейт {self.ml_gate} + ATR % {self.aq_kind} q {self.aq_q} W {self.aq_w} — "
                    f"после ML {n_before}, после ATR % и окна {int((~drop).sum())}")
        return dataframe
