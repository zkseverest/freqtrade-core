"""
MRRangePredFile — ступень M v2 ветки MR-Range: ML-гейт по ГОТОВЫМ предсказаниям из файла (одна модель на все пары `ml_pooled.py`), без FreqAI.

Бриф: `agent/factory/briefs/MR_Range_ML_2026-10.md` §9.4 E («проверка во freqtrade — гейт по предсказаниям из файла + порог из файла»).
Журнал: `user-data-ai/strategies/MR_Range_ML_Research.md`. Наследует `MRRangeBaseline` (md5 5fc41959, не тронут); FreqAI не используется,
исполнение (вход, стоп, средняя, тайм-стоп, барьер, запрет перевхода) — целиком базы.

* предсказания — `mr.ml.pred_dir/<пара>.feather` (дамп формата FreqAI: date, do_predict, &-<голова>, ref_*), склейка по date; нет файла → do_predict 0;
* гейт `mr.ml.gate` — `analytics.signals.mr_gate.gate_mask` (тот же код, что стенд и `MRRangeFreqAI`); события порога — сигналы правил без
  `trade_from` с do_predict == 1;
* порог по портфелю (опция стенда `pf<N>`): `mr.ml.pf_events` (файл событий стенда `<pred_dir>/_pf/<ключ узла>.feather`) + `mr.ml.pf_window` —
  `mr_gate.portfolio_threshold` (последние N событий всех пар строго раньше бара); иначе — порог по событиям пары (`pred_window`, `pred_min_events`).
Код гейта продублирован из `MRRangeFreqAI.populate_entry_trend` намеренно: движок FreqAI v1 / T4 не меняется (регрессия не нужна).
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
from analytics.signals import mr_gate  # noqa: E402

logger = logging.getLogger(__name__)


class MRRangePredFile(MRRangeBaseline):
    """Правила MR-Range + ML-гейт по предсказаниям из файла (объединённая модель) и порогу по портфелю из файла событий."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        ml = dict(self.mr.get("ml", {}) or {})
        self.ml_gate: str = str(ml.get("gate", "none"))
        self.ml_window: int = int(ml.get("pred_window", mr_gate.WINDOW_DEFAULT))
        self.ml_min_events: int = int(ml.get("pred_min_events", mr_gate.MIN_EVENTS_DEFAULT))
        self.ml_carrier = ml.get("carrier")
        self.pred_dir: str = str(ml.get("pred_dir", ""))
        self.pf_events: str = str(ml.get("pf_events", "") or "")
        self.pf_window: int = int(ml.get("pf_window", 0) or 0)
        self._pf_cache: Dict = {}

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe
        path = os.path.join(self.pred_dir, f"{metadata['pair'].split('/')[0]}.feather")
        if not os.path.exists(path):
            dataframe["do_predict"] = 0.0
            logger.warning(f"MR-PF {metadata['pair']}: нет файла предсказаний {path} — do_predict 0")
            return dataframe
        pdf = pd.read_feather(path)
        pdf["date"] = pd.to_datetime(pdf["date"], utc=True)
        cols = ["date", "do_predict"] + [c for c in pdf.columns if c.startswith("&-") or c.startswith("ref_")]
        pdf = pdf[cols].drop_duplicates("date")
        out = dataframe.merge(pdf, on="date", how="left")
        out["do_predict"] = out["do_predict"].fillna(0.0)
        out.index = dataframe.index
        logger.info(f"MR-PF {metadata['pair']}: предсказаний do_predict=1 — {int((out['do_predict'] == 1).sum())} из {len(out)}")
        return out

    def _pf_threshold(self, dates: pd.Series, head: str, q: float) -> np.ndarray:
        """Порог по портфелю на барах кадра (в моменты событий; прочие бары — NaN)."""
        if "ev" not in self._pf_cache:
            self._pf_cache["ev"] = pd.read_feather(self.pf_events)
        k = (head, float(q))
        if k not in self._pf_cache:
            ev = self._pf_cache["ev"]
            self._pf_cache[k] = mr_gate.portfolio_threshold(ev["t"].to_numpy(), ev[head].to_numpy(dtype=float), q, self.pf_window,
                                                            self.ml_min_events)
        ut, thr = self._pf_cache[k]
        bt = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns").asi8
        out = np.full(len(bt), np.nan)
        if len(ut):
            pos = np.clip(np.searchsorted(ut, bt), 0, len(ut) - 1)
            hit = ut[pos] == bt
            out[hit] = thr[pos[hit]]
        return out

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty or "do_predict" not in dataframe.columns:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe
        trade_from = self.mr.get("trade_from")
        self.mr["trade_from"] = None                     # события порога — сигналы на всей истории
        try:
            dataframe = super().populate_entry_trend(dataframe, metadata)
        finally:
            self.mr["trade_from"] = trade_from
        ev_l = dataframe["enter_long"].to_numpy() == 1
        ev_s = dataframe["enter_short"].to_numpy() == 1
        preds = {c[2:]: dataframe[c].to_numpy(dtype=float) for c in dataframe.columns if c.startswith("&-")}
        for c in [c for c in dataframe.columns if c.startswith("ref_")]:
            v = dataframe[c].to_numpy(dtype=float)
            preds[c] = v
            preds["n" + c] = -v
        thr_ext = None
        if self.pf_window > 0 and self.ml_gate not in ("none", "base_dp"):
            _, heads = mr_gate.parse_spec(self.ml_gate, self.ml_carrier)
            thr_ext = {h: self._pf_threshold(dataframe["date"], h, q) for h, q in heads}
        dp = dataframe["do_predict"].to_numpy(dtype=float)
        ok = mr_gate.gate_mask(self.ml_gate, preds, ev_l, ev_s, dp, carrier=self.ml_carrier, window=self.ml_window,
                               min_events=self.ml_min_events, thr_ext=thr_ext)
        if self.ml_gate == "none":
            ok = dp == 1.0                                # база на популяции предсказаний
        if trade_from:
            ok &= (dataframe["date"] >= pd.Timestamp(trade_from, tz="UTC")).to_numpy()
        dataframe.loc[~(ev_l & ok), "enter_long"] = 0
        dataframe.loc[~(ev_s & ok), "enter_short"] = 0
        drop = ~((dataframe["enter_long"] == 1) | (dataframe["enter_short"] == 1))
        if "enter_tag" in dataframe.columns:
            dataframe.loc[drop, "enter_tag"] = None
        logger.info(f"MR-PF {metadata.get('pair')}: гейт {self.ml_gate} (pf {self.pf_window}) — сигналов правил {int(ev_l.sum() + ev_s.sum())}, "
                    f"после гейта и окна {int((~drop).sum())}")
        return dataframe
