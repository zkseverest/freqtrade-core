"""
MRRangeATRq — ступень R ветки MR-Range: правило ATR % как ось фильтра входа (v3 цикла M, бриф `agent/factory/briefs/MR_Range_ML_2026-10.md` §10.2 D;
live-режим порога по портфелю — решение пользователя 06.10.2026, журнал части 2 «v4p»).

Журнал: `user-data-ai/strategies/MR_Range_ML_Research.md`. Наследует `MRRangeBaseline` (md5 5fc41959, не тронут — регрессия базы не нужна);
исполнение (вход, стоп, средняя, тайм-стоп, барьер, запрет перевхода) — целиком базы. ML не используется.

Правило (то же, что ось `atrq` стенда `analytics/runs/mr_range/mr_stand.py`): сигнал правил проходит, если ATR14 / close сигнального бара
СТРОГО выше q-перцентиля ATR14 / close на последних W событиях, строго раньше текущего бара (shift(1)); меньше `min` событий — нет входа.
События — сигналы правил узла БЕЗ `trade_from` (вся загруженная история; для паритета со стендом прогон начинать с начала данных 2020-01).

    "mr": {..., "atrq": {"kind": "pair", "q": 0.4, "w": 30, "min": 10}}            — порог по событиям пары (`mr_gate.event_threshold`)
    "mr": {..., "atrq": {"kind": "portfolio", "q": 0.4, "w": 100, "min": 10,
                         "events": "<путь к out/_atrq_pf/<tf>_<ключ узла>.feather>"}}  — порог по событиям всех пар из ФАЙЛА стенда (бэктест v3)
    "mr": {..., "atrq": {"kind": "portfolio", "q": 0.4, "w": 100, "min": 10}}        — порог по событиям всех пар, считается ВНУТРИ бота
                                                                                    (live / dry и бэктест; 06.10.2026)

Порог внутри бота: каждая пара при расчёте индикаторов кладёт свои события (время сигнального бара, ATR14 / close) в общее хранилище
стратегии — на ПОЛНОМ кадре (в dry / live — с историей с диска `hist_days`, поэтому окно W событий набирается сразу после старта);
решение принимается в `confirm_trade_entry` (в live к этому моменту все пары белого списка уже проанализированы в текущем цикле,
в бэктесте — до симуляции): порог = `mr_gate.portfolio_threshold` по объединению событий всех пар строго раньше сигнального бара.
Регрессия 06.10: бэктест 35 пар (конфигурация bot41) порог-внутри-бота = порог-из-файла стенда бит-в-бит по сделкам.
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame

for _p in ("/home/dev/trade", "/home/dev/trade/analytics", "/freqtrade", "/freqtrade/user_data/strategies_mr", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)

from MRRangeBaseline import MRRangeBaseline  # noqa: E402
from analytics.signals import mr_gate  # noqa: E402

logger = logging.getLogger(__name__)


class MRRangeATRq(MRRangeBaseline):
    """Правила MR-Range + фильтр «ATR % выше скользящего перцентиля событий» (по паре или по портфелю)."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        aq: Dict = dict(self.mr.get("atrq", {}) or {})
        self.aq_kind: str = str(aq.get("kind", "off"))
        self.aq_q: float = float(aq.get("q", 0.4))
        self.aq_w: int = int(aq.get("w", 30 if self.aq_kind == "pair" else 100))
        self.aq_min: int = int(aq.get("min", 10))
        self.aq_events: str = str(aq.get("events", "") or "")
        self._aq_cache: Dict = {}
        # порог по портфелю без файла событий — считается внутри бота (live / dry / бэктест)
        self.aq_live: bool = self.aq_kind == "portfolio" and not self.aq_events
        self._aq_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}   # пара → (время сигналов, нс UTC; ATR14 / close)
        self._aq_store_ver: int = 0
        self._aq_thr_ver: int = -1
        self._aq_thr: Tuple[np.ndarray, np.ndarray] = (np.array([], dtype=np.int64), np.array([], dtype=float))
        if self.aq_kind not in ("off", "pair", "portfolio"):
            raise ValueError(f"mr.atrq.kind {self.aq_kind}")
        if self.aq_kind == "portfolio" and self.aq_events and not os.path.exists(self.aq_events):
            raise ValueError(f"mr.atrq.events: нет файла событий {self.aq_events}")
        if self.aq_live:
            logger.info(f"MR-ATRq: порог по портфелю внутри бота — q {self.aq_q}, W {self.aq_w}, min {self.aq_min}")

    # ------------------------------------------------------------------------------------------
    # Порог из файла стенда (бэктест v3)
    # ------------------------------------------------------------------------------------------
    def _pf_threshold(self, dates: pd.Series) -> np.ndarray:
        """Порог ATR % по портфелю на барах кадра (в моменты событий; прочие бары — NaN) — события из файла стенда."""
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

    # ------------------------------------------------------------------------------------------
    # Порог внутри бота: хранилище событий всех пар
    # ------------------------------------------------------------------------------------------
    def _rule_signals(self, df: DataFrame, metadata: dict) -> Tuple[np.ndarray, np.ndarray]:
        """Сигналы правил узла (лонг, шорт) на кадре df БЕЗ окна `trade_from` — те же фильтры, что у входов базы."""
        trade_from = self.mr.get("trade_from")
        self.mr["trade_from"] = None
        try:
            tmp = MRRangeBaseline.populate_entry_trend(self, df.copy(), metadata)
        finally:
            self.mr["trade_from"] = trade_from
        return tmp["enter_long"].to_numpy() == 1, tmp["enter_short"].to_numpy() == 1

    def _indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Индикаторы базы + (порог внутри бота) события пары на ПОЛНОМ кадре в общее хранилище."""
        dataframe = super()._indicators(dataframe, metadata)
        if self.aq_live:
            ev_l, ev_s = self._rule_signals(dataframe, metadata)
            ev = ev_l | ev_s
            with np.errstate(invalid="ignore", divide="ignore"):
                natr = (dataframe["atr14"] / dataframe["close"]).to_numpy(dtype=float)
            # время строго в нс: колонка date у freqtrade может быть datetime64[ms] (feather) — тогда .asi8 даёт мс (грабли unit ms/ns, бриф §9)
            t = pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True)).as_unit("ns").asi8
            self._aq_store[metadata["pair"]] = (t[ev].astype(np.int64), natr[ev])
            self._aq_store_ver += 1
            logger.info(f"MR-ATRq {metadata['pair']}: событий пары в хранилище порога {int(ev.sum())} "
                        f"({pd.Timestamp(int(t[0]), tz='UTC').date()} … {pd.Timestamp(int(t[-1]), tz='UTC').date()})")
        return dataframe

    def _live_threshold(self) -> Tuple[np.ndarray, np.ndarray]:
        """(моменты событий, порог) по объединению событий всех пар хранилища; пересчёт только при изменении хранилища."""
        if self._aq_thr_ver != self._aq_store_ver:
            if self._aq_store:
                t = np.concatenate([v[0] for v in self._aq_store.values()])
                s = np.concatenate([v[1] for v in self._aq_store.values()])
                self._aq_thr = mr_gate.portfolio_threshold(t, s, self.aq_q, self.aq_w, self.aq_min)
            else:
                self._aq_thr = (np.array([], dtype=np.int64), np.array([], dtype=float))
            self._aq_thr_ver = self._aq_store_ver
            logger.info(f"MR-ATRq: порог по портфелю пересчитан — пар в хранилище {len(self._aq_store)}, "
                        f"событий {sum(len(v[0]) for v in self._aq_store.values())}, моментов {len(self._aq_thr[0])}")
        return self._aq_thr

    def _live_pass(self, pair: str, signal_t: pd.Timestamp) -> Optional[bool]:
        """Проходит ли сигнал пары на баре signal_t порог по портфелю; None — события / порога нет (вход запрещён)."""
        st = self._aq_store.get(pair)
        if st is None or not len(st[0]):
            return None
        tn = int(pd.Timestamp(signal_t).as_unit("ns").value)
        i = int(np.searchsorted(st[0], tn))
        if i >= len(st[0]) or st[0][i] != tn:
            return None                                   # сигнального бара нет среди событий пары
        natr = float(st[1][i])
        ut, thr = self._live_threshold()
        j = int(np.searchsorted(ut, tn))
        if j >= len(ut) or ut[j] != tn:
            return None
        th = float(thr[j])
        if not np.isfinite(natr) or not np.isfinite(th):
            return None
        return natr > th

    # ------------------------------------------------------------------------------------------
    # Входы
    # ------------------------------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty or self.aq_kind == "off" or self.aq_live:
            # порог внутри бота: сигналы правил остаются в кадре (видны во FreqUI), решение — в confirm_trade_entry
            return super().populate_entry_trend(dataframe, metadata)
        trade_from = self.mr.get("trade_from")
        self.mr["trade_from"] = None                     # события порога — сигналы на всей загруженной истории
        try:
            dataframe = super().populate_entry_trend(dataframe, metadata)
        finally:
            self.mr["trade_from"] = trade_from
        ev_l = dataframe["enter_long"].to_numpy() == 1
        ev_s = dataframe["enter_short"].to_numpy() == 1
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = (dataframe["atr14"] / dataframe["close"]).to_numpy(dtype=float)
        if self.aq_kind == "pair":
            thr = mr_gate.event_threshold(sc, ev_l | ev_s, self.aq_q, self.aq_w, self.aq_min)
        else:
            thr = self._pf_threshold(dataframe["date"])
        with np.errstate(invalid="ignore"):
            ok = sc > thr
        if trade_from:
            ok &= (dataframe["date"] >= pd.Timestamp(trade_from, tz="UTC")).to_numpy()
        dataframe.loc[~(ev_l & ok), "enter_long"] = 0
        dataframe.loc[~(ev_s & ok), "enter_short"] = 0
        drop = ~((dataframe["enter_long"] == 1) | (dataframe["enter_short"] == 1))
        if "enter_tag" in dataframe.columns:
            dataframe.loc[drop, "enter_tag"] = None
        logger.info(f"MR-ATRq {metadata.get('pair')}: {self.aq_kind} q {self.aq_q} W {self.aq_w} — сигналов правил {int(ev_l.sum() + ev_s.sum())}, "
                    f"после фильтра и окна {int((~drop).sum())}")
        return dataframe

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if not super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
            return False
        if not self.aq_live:
            return True
        signal_bar = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())   # сигнальный бар = бар перед баром входа
        ok = self._live_pass(pair, signal_bar)
        if ok is None:
            st = self._aq_store.get(pair)
            near = ""
            if st is not None and len(st[0]):
                tn = int(pd.Timestamp(signal_bar).value)
                i = int(np.clip(np.searchsorted(st[0], tn), 0, len(st[0]) - 1))
                near = f"; ближайшее событие пары {pd.Timestamp(int(st[0][i]), tz='UTC')} (всего {len(st[0])})"
            logger.info(f"MR-ATRq {pair}: сигнал {signal_bar} — порога по портфелю нет (мало событий или бар не в хранилище), вход запрещён; "
                        f"пар в хранилище {len(self._aq_store)}{near}")
            return False
        if not ok:
            logger.info(f"MR-ATRq {pair}: сигнал {signal_bar} отсеян порогом по портфелю (q {self.aq_q}, W {self.aq_w})")
        return bool(ok)
