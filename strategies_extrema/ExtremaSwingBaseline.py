"""
ExtremaSwingBaseline — движок freqtrade (без FreqAI) для узлов фабрики Extrema_Swing цикл 2 «вход у подтверждённого экстремума»
(бриф `agent/factory/briefs/Extrema_Swing_v2_2026-10.md` §3 x4; журнал `user-data-ai/strategies/Extrema_Swing_Research.md`).

Одна точка истины — `analytics/signals/extrema_core.py`: детекторы экстремумов (ZigZag по ATR, `ext_O`), таблица сигналов с признаками
фильтров D1–D8 (`signal_table`, только бары ≤ бара подтверждения) и сами фильтры (`FILTERS`, `filter_mask`). Движок исполняет то же,
что стенд `analytics/runs/extrema/extrema_stand.py`:
  * сигнал — бар подтверждения экстремума c (переключение ноги), лонг от минимума / шорт от максимума; вход freqtrade — open[c + 1];
    одна позиция на пару (freqtrade: одна открытая сделка на пару, вход на баре выхода не делается);
  * стоп (custom_stoploss, абсолютный уровень): k × ATR14[c] от цены входа или структурный — экстремум A ∓ 0.5 ATR14[c];
  * выходы: take — тейк k × ATR14[c] от цены входа через `custom_roi` (ROI с ценой закрытия ровно на уровне: касание внутри свечи,
    открытие за уровнем → open, стоп в той же свече раньше ROI); trail — стоп переносится к каждому новому подтверждённому экстремуму
    своего вида (цена ∓ 0.5 ATR14 бара подтверждения), только в сторону сделки, по ЗАКРЫТЫМ барам ТФ; rev — подтверждение следующего
    экстремума против (по последнему закрытому бару, исполнение — open следующего); барьер — bh часов удержания (open бара входа + bh);
  * параметры узла — блок `xs` конфига (строка узла стенда `det=…|tf=…|sd=…|ex=…|st=…|tp=…|bh=…|f=…|lim=…`), перекрывает
    значения параметров по умолчанию; плечо — `xs.leverage` (3; отчёт — и 5).
Входы — с `xs.trade_from` (2022-01-01), у пар с поздним листингом — с года `extrema_core.FIRST_YEAR` (как окно стенда);
`--timerange` — от начала истории (прогрев детекторов и ранга волатильности за 365 дней — как у стенда, #44).
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_minutes
from freqtrade.persistence import Trade
from freqtrade.strategy import CategoricalParameter, DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute

for _p in ("/home/dev/trade", str(Path(__file__).resolve().parents[2])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analytics.signals import extrema_core as xc  # noqa: E402

logger = logging.getLogger(__name__)

STRUCT_PAD = 0.5                     # структурный стоп и шаг трейлинга: экстремум ∓ 0.5 ATR14 (как стенд)
FINALIST_FILTERS = ["off", "ra15", "ll+ra15", "str2", "vr90+ll", "vr90", "vr67+ra15", "cr38"]


class ExtremaSwingBaseline(IStrategy):
    """Исполнитель узла Extrema_Swing: детектор × сторона × фильтры × выход × стоп / тейк × барьер (см. docstring модуля)."""

    INTERFACE_VERSION = 3
    timeframe = "2h"
    can_short = True
    startup_candle_count = 0                   # прогрев — с начала данных: --timerange от старта истории
    stoploss = -0.99                           # фактический стоп — custom_stoploss
    use_custom_stoploss = True
    trailing_stop = False
    minimal_roi = {"0": 100.0}                 # обычный ROI выключен, тейк — custom_roi
    use_custom_roi = True
    use_exit_signal = True                     # нужен для вызова custom_exit
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    process_only_new_candles = True

    # параметры узла (по умолчанию — финалист F3 x3; перекрываются блоком `xs` конфига)
    xs_det = CategoricalParameter(list(xc.DETECTORS), default="zz20hl", space="buy", optimize=False)
    xs_side = CategoricalParameter(["long", "short"], default="short", space="buy", optimize=False)
    xs_filters = CategoricalParameter(FINALIST_FILTERS, default="str2", space="buy", optimize=False)
    xs_exit = CategoricalParameter(["take", "trail", "rev"], default="take", space="sell", optimize=False)
    xs_stop = CategoricalParameter(["2", "1", "3", "struct", "none"], default="2", space="sell", optimize=False)
    xs_take = DecimalParameter(0.0, 6.0, default=4.0, decimals=1, space="sell", optimize=False)
    xs_barrier_h = IntParameter(0, 240, default=120, space="sell", optimize=False)
    xs_leverage = DecimalParameter(1.0, 10.0, default=3.0, decimals=1, space="buy", optimize=False)

    def bot_start(self, **kwargs) -> None:
        """Перекрыть параметры узлом из блока `xs` конфига; кэш рядов пар для callbacks."""
        cfg: Dict = self.config.get("xs", {})
        node = cfg.get("node", "")
        if node:
            d = dict(x.split("=", 1) for x in node.split("|"))
            if d.get("tf", self.timeframe) != self.timeframe:
                raise ValueError(f"узел {node}: ТФ {d['tf']} ≠ ТФ движка {self.timeframe} (для 4h — ExtremaSwingBaseline4h)")
            for f in ([] if d["f"] == "off" else d["f"].split("+")):
                if f not in xc.FILTERS:
                    raise ValueError(f"фильтр {f}")
            self.xs_det.value = d["det"]
            self.xs_side.value = "long" if d["sd"] == "L" else "short"
            self.xs_filters.value = d["f"]
            self.xs_exit.value = d["ex"]
            self.xs_stop.value = d["st"]
            self.xs_take.value = float(d["tp"])
            self.xs_barrier_h.value = int(d["bh"])
        if "leverage" in cfg:
            self.xs_leverage.value = float(cfg["leverage"])
        self._trade_from = pd.Timestamp(cfg.get("trade_from", "2022-01-01"), tz="UTC")
        self._tf = timedelta(minutes=timeframe_to_minutes(self.timeframe))
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._sl: Dict[int, float] = {}
        logger.info("ExtremaSwingBaseline %s: %s %s f=%s выход=%s стоп=%s тейк=%s барьер=%s ч плечо=%s с %s", self.timeframe,
                    self.xs_det.value, self.xs_side.value, self.xs_filters.value, self.xs_exit.value, self.xs_stop.value,
                    self.xs_take.value, self.xs_barrier_h.value, self.xs_leverage.value, self._trade_from.date())

    # ------------------------------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Сигналы детектора, фильтры и уровни — из extrema_core (signal_table / filter_mask); ряды для callbacks — в кэш."""
        if dataframe.empty:
            return dataframe
        sgn = 1 if self.xs_side.value == "long" else -1
        d = dataframe[["date", "open", "high", "low", "close", "volume"]].copy()
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
        n = len(d)
        bf = xc.bar_features(d, self.timeframe)
        sig = xc.signal_table(d, self.xs_det.value, bf)
        own = sig[sig["s"].to_numpy() == sgn]
        sel = xc.filter_mask(own, self.xs_filters.value) & np.isfinite(own["atr_c"].to_numpy(float))
        s = own[sel]
        c = s["c"].to_numpy(int)
        ent = np.zeros(n, dtype=int)
        ent[c] = 1
        atr_c = np.full(n, np.nan)
        atr_c[c] = s["atr_c"].to_numpy(float)
        a_px = np.full(n, np.nan)
        a_px[c] = s["a_px"].to_numpy(float)
        nxt = np.full(n, -1, dtype=int)
        nxt[c] = s["nxt_c"].to_numpy(int)
        # трейлинг: последний подтверждённый экстремум своего вида на каждом баре (все экстремумы вида, без фильтра)
        oc = own["c"].to_numpy(int)
        lvl = own["a_px"].to_numpy(float) - sgn * STRUCT_PAD * own["atr_c"].to_numpy(float)
        k = np.searchsorted(oc, np.arange(n), side="right") - 1
        dataframe["xs_sig"] = ent
        self._cache[metadata["pair"]] = {
            "date": d.index.values.astype("datetime64[ns]").astype(np.int64),
            "atr_c": atr_c, "a_px": a_px, "nxt": nxt,
            "lc": np.where(k >= 0, oc[np.maximum(k, 0)], -1), "lv": np.where(k >= 0, lvl[np.maximum(k, 0)], np.nan),
        }
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        base = metadata["pair"].split("/")[0]
        start = max(self._trade_from, pd.Timestamp(f"{xc.FIRST_YEAR.get(base, 2022)}-01-01", tz="UTC"))
        allowed = pd.to_datetime(dataframe["date"], utc=True) >= start
        col = "enter_long" if self.xs_side.value == "long" else "enter_short"
        dataframe.loc[allowed & (dataframe["xs_sig"] == 1), [col, "enter_tag"]] = (1, f"xs_{self.xs_det.value}_{self.xs_filters.value}")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    # ------------------------------------------------------------------------------------------
    def _signal_idx(self, pair: str, trade: Trade) -> Optional[int]:
        """Индекс бара сигнала (open бара входа − ТФ) в кэше пары."""
        c = self._cache.get(pair)
        if c is None:
            return None
        t = pd.Timestamp(trade.open_date_utc - self._tf).value
        i = int(np.searchsorted(c["date"], t))
        return i if i < len(c["date"]) and c["date"][i] == t else None

    def _closed_idx(self, pair: str, current_time: datetime) -> int:
        """Индекс последнего ЗАКРЫТОГО бара ТФ на момент current_time."""
        c = self._cache[pair]
        return int(np.searchsorted(c["date"], pd.Timestamp(current_time - self._tf).value, side="right")) - 1

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, after_fill: bool, **kwargs) -> Optional[float]:
        """Стоп с бара сигнала (k ATR от входа / структурный); trail — подтягивание к экстремумам своего вида по закрытым барам."""
        i = self._signal_idx(pair, trade)
        if i is None:
            return None
        c = self._cache[pair]
        sgn = -1.0 if trade.is_short else 1.0
        sl = self._sl.get(trade.id)
        if sl is None:
            st = self.xs_stop.value
            if st == "struct":
                sl = float(c["a_px"][i] - sgn * STRUCT_PAD * c["atr_c"][i])
            elif st == "none":
                sl = float("nan")
            else:
                sl = float(trade.open_rate - sgn * float(st) * c["atr_c"][i])
            self._sl[trade.id] = sl
        if self.xs_exit.value == "trail":
            k = self._closed_idx(pair, current_time)
            if k >= 0 and c["lc"][k] > i and np.isfinite(c["lv"][k]):
                lv = float(c["lv"][k])
                sl = lv if not np.isfinite(sl) else (max(sl, lv) if sgn > 0 else min(sl, lv))
                self._sl[trade.id] = sl
        if not np.isfinite(sl):
            return None
        return stoploss_from_absolute(sl, current_rate, is_short=trade.is_short, leverage=trade.leverage)

    def custom_roi(self, pair: str, trade: Trade, current_time: datetime, trade_duration: int, entry_tag: Optional[str],
                   side: str, **kwargs) -> Optional[float]:
        """Тейк k × ATR14[c] от цены входа: ROI, цена закрытия которого ровно равна уровню тейка (calc_profit_ratio уровня)."""
        if self.xs_exit.value != "take" or float(self.xs_take.value) <= 0:
            return None
        i = self._signal_idx(pair, trade)
        if i is None:
            return None
        sgn = -1.0 if trade.is_short else 1.0
        tp = float(trade.open_rate + sgn * float(self.xs_take.value) * self._cache[pair]["atr_c"][i])
        return float(trade.calc_profit_ratio(tp))

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs) -> Optional[str]:
        """Барьер по времени и «переворот» — подтверждение следующего экстремума против по последнему закрытому бару."""
        bh = int(self.xs_barrier_h.value)
        if bh > 0 and current_time >= trade.open_date_utc + timedelta(hours=bh):
            return "xs_barrier"
        if self.xs_exit.value != "rev":
            return None
        i = self._signal_idx(pair, trade)
        if i is None:
            return None
        nx = int(self._cache[pair]["nxt"][i])
        if nx >= 0 and self._closed_idx(pair, current_time) >= nx:
            return "xs_rev"
        return None

    def leverage(self, pair: str, current_time: datetime, current_rate: float, proposed_leverage: float,
                 max_leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        return float(min(self.xs_leverage.value, max_leverage))


class ExtremaSwingBaseline4h(ExtremaSwingBaseline):
    """Тот же исполнитель на ТФ 4h (узлы переноса x2b: tf=4h)."""

    timeframe = "4h"


class ExtremaSwingZ(ExtremaSwingBaseline):
    """Цикл 3 (бриф `agent/factory/briefs/Extrema_Swing_v3_2026-10.md` §2 z3): исполнитель узлов медвежьих сетапов Z1–Z7 стенда
    `analytics/runs/extrema/z_stand.py` (строка узла `z=…|v=…|tf=…|sd=…|st=…|tp=…|bh=…|lim=…` в блоке `xs` конфига).

    Сигналы, структурный стоп и «опора» — `extrema_core.z_detect` (одна точка истины со стендом). Исполнение как у стенда:
      * вход — open бара после бара триггера; сигнал, у которого цена входа уже за стопом (R ≤ 0), отклоняется (`confirm_trade_entry`);
      * стоп (custom_stoploss, абсолютный уровень): struct — стоп детектора; k — k × ATR14 бара триггера от цены входа;
      * выходы: r2 / r3 — тейк 2R / 3R от фактического стопа (custom_roi); sup — «до следующей опоры» (если дальше входа); trail — стоп
        переносится за каждый новый подтверждённый экстремум ZigZag 2 ATR против сделки (± 0.5 ATR14 бара подтверждения) по закрытым барам;
        барьер — bh часов удержания (как базовый класс);
      * Z1 — шорт (sd = S) или контрольное зеркало-лонг (sd = L); Z2–Z7 — только шорт.
    """

    xs_z = CategoricalParameter(list(xc.Z_SETUPS), default="Z1", space="buy", optimize=False)
    xs_zvar = CategoricalParameter(["ref", "M:e200_4h,rt:fake", "M:e50_4h,rt:fake", "M:e200_4h,rt:fake,tr:b",
                                    "M:e50_4h,rt:fake,tr:c"], default="M:e200_4h,rt:fake", space="buy", optimize=False)
    xs_ztp = CategoricalParameter(["r2", "r3", "sup", "trail", "none"], default="r2", space="sell", optimize=False)

    def bot_start(self, **kwargs) -> None:
        """Параметры узла Z из блока `xs` конфига (вариант сетапа проверяется `extrema_core.z_params`)."""
        cfg: Dict = self.config.get("xs", {})
        node = cfg.get("node", "")
        if node:
            d = dict(x.split("=", 1) for x in node.split("|"))
            if d.get("tf", self.timeframe) != self.timeframe:
                raise ValueError(f"узел {node}: ТФ {d['tf']} ≠ ТФ движка {self.timeframe}")
            xc.z_params(d["z"], d["v"])
            self.xs_z.value, self.xs_zvar.value = d["z"], d["v"]
            self.xs_side.value = "long" if d["sd"] == "L" else "short"
            self.xs_stop.value = d["st"]
            # цикл 5: выход — компоненты через «+» (первый сработавший): уровни r2 / r3 / sup / e2_*, трейлинг, правила-закрытия X_RULES
            self._tp_comps = d["tp"].split("+")
            ok = {"r2", "r3", "sup", "trail", "none"} | set(xc.X_RULES) | set(xc.X_E2_MA)
            bad = [x for x in self._tp_comps if x not in ok]
            if bad or (d.get("ix", "off") != "off") or (d.get("sz", "off") not in ("off", "s3w", "s4")):
                raise ValueError(f"узел {node}: движок не исполняет {bad or 'слои ix / sz'}")
            # цикл 5 (e6): сайзинг S3 «недельный тренд» / S4 «глубина под средней» — множитель стейка clip(κ · сырой, lo, hi);
            # κ, границы и терцили глубины — из стенда (`e_stand.py size`, блок xs.sizing конфига)
            self._sz = d.get("sz", "off")
            self._szp = cfg.get("sizing", {})
            if self._sz != "off" and self._szp.get("kind") != self._sz:
                raise ValueError(f"узел {node}: блок xs.sizing ({self._szp.get('kind')}) ≠ sz={self._sz}")
            self.xs_ztp.value = d["tp"] if d["tp"] in ("r2", "r3", "sup", "trail", "none") else "none"
            self.xs_barrier_h.value = int(d["bh"])
        else:
            self._tp_comps = [self.xs_ztp.value]
            self._sz, self._szp = "off", {}
        if self.xs_z.value != "Z1" and self.xs_side.value != "short":
            raise ValueError(f"{self.xs_z.value}: только шорт")
        self.xs_exit.value = "trail" if "trail" in self._tp_comps else "take"
        if "leverage" in cfg:
            self.xs_leverage.value = float(cfg["leverage"])
        self._trade_from = pd.Timestamp(cfg.get("trade_from", "2022-01-01"), tz="UTC")
        self._tf = timedelta(minutes=timeframe_to_minutes(self.timeframe))
        self._data_dir = Path(cfg.get("data_dir", "/freqtrade/user_data/data/binance/futures"))
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._sl: Dict[int, float] = {}
        logger.info("ExtremaSwingZ %s: %s v=%s %s стоп=%s выход=%s барьер=%s ч плечо=%s с %s", self.timeframe, self.xs_z.value,
                    self.xs_zvar.value, self.xs_side.value, self.xs_stop.value, self.xs_ztp.value, self.xs_barrier_h.value,
                    self.xs_leverage.value, self._trade_from.date())

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Сигналы и уровни сетапа — `extrema_core.z_detect`; трейлинг — подтверждённые экстремумы ZigZag 2 ATR против сделки."""
        if dataframe.empty:
            return dataframe
        sgn = 1 if self.xs_side.value == "long" else -1
        d = dataframe[["date", "open", "high", "low", "close", "volume"]].copy()
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
        n = len(d)
        fp = self._data_dir / f"{metadata['pair'].split('/')[0]}_USDT_USDT-1h-funding_rate.feather"
        zc = xc.z_context(d, self.timeframe, pd.read_feather(fp) if fp.exists() else None)
        det = xc.z_detect(zc, self.xs_z.value, self.xs_zvar.value, sgn)
        trig = det["trig"]
        # знаковое пространство стенда → обычные цены: уровень = sgn × знаковый уровень
        stop_raw = np.where(trig, sgn * det["stop_s"], np.nan)
        sup_raw = np.where(trig, sgn * det["sup_s"], np.nan)
        piv = xc.pivots_zigzag(d, 2.0, "hl", zc["atr"])
        own = piv[piv["kind"].to_numpy(int) == -sgn]                 # шорт — максимумы, лонг — минимумы
        oc = own["conf_idx"].to_numpy(int)
        lvl = own["price"].to_numpy(float) - sgn * STRUCT_PAD * zc["atr"][oc]
        k = np.searchsorted(oc, np.arange(n), side="right") - 1
        # цикл 5: правила-закрытия (условие на закрытии бара → выход open следующего) и уровень цели E2 (обычные цены)
        p = xc.z_params(self.xs_z.value, self.xs_zvar.value)
        xr = np.zeros(n, dtype=bool)
        for comp in self._tp_comps:
            if comp in xc.X_RULES:
                xr |= xc.z_exit_cond(zc, comp, p, sgn)
        e2 = next((x for x in self._tp_comps if x in xc.X_E2_MA), None)
        szs = None                                                     # сырой множитель стейка по бару сигнала (как `e_stand.size_score`)
        if self._sz == "s3w":
            tr = sgn * xc.weekly_trend(d)
            szs = np.where(tr > 0, 1.5, np.where(tr < 0, 0.5, 1.0))
        elif self._sz == "s4":
            mtf, mper = xc.Z1_M[str(p["M"])]
            with np.errstate(invalid="ignore", divide="ignore"):
                x = sgn * (zc["c"] - xc._htf(zc, mtf, f"e{mper}")) / zc["atr_d"]
            q1, q2 = float(self._szp["q1"]), float(self._szp["q2"])
            szs = np.where(x >= q2, 1.5, np.where(x <= q1, 0.5, 1.0))
        dataframe["xs_sig"] = trig.astype(int)
        self._cache[metadata["pair"]] = {
            "date": d.index.values.astype("datetime64[ns]").astype(np.int64),
            "atr_c": np.where(trig, zc["atr"], np.nan), "stop": stop_raw, "sup": sup_raw,
            "lc": np.where(k >= 0, oc[np.maximum(k, 0)], -1), "lv": np.where(k >= 0, lvl[np.maximum(k, 0)], np.nan),
            "xr": xr, "has_xr": bool(xr.any()), "e2": sgn * xc.z_exit_level(zc, e2, sgn) if e2 else None, "szs": szs,
        }
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        base = metadata["pair"].split("/")[0]
        start = max(self._trade_from, pd.Timestamp(f"{xc.FIRST_YEAR.get(base, 2022)}-01-01", tz="UTC"))
        allowed = pd.to_datetime(dataframe["date"], utc=True) >= start
        col = "enter_long" if self.xs_side.value == "long" else "enter_short"
        dataframe.loc[allowed & (dataframe["xs_sig"] == 1), [col, "enter_tag"]] = (1, f"xs_{self.xs_z.value}")
        return dataframe

    def _init_stop(self, pair: str, i: int, open_rate: float, is_short: bool) -> float:
        """Начальный стоп в обычных ценах: структурный стоп детектора или k ATR14 бара триггера от цены входа."""
        c = self._cache[pair]
        sgn = -1.0 if is_short else 1.0
        if self.xs_stop.value == "struct":
            return float(c["stop"][i])
        return float(open_rate - sgn * float(self.xs_stop.value) * c["atr_c"][i])

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """Вход — только на открытии свечи ТФ узла (как стенд: open бара после бара триггера); с --timeframe-detail freqtrade иначе
        входит повторно на свече детали внутри той же свечи ТФ после выхода (сверка BTC + ZEC 23.10: входы 13:00 / 15:00 на 2h).
        Сигнал, у которого цена входа уже за стопом (R ≤ 0), не торгуется (как стенд)."""
        tfm = timeframe_to_minutes(self.timeframe)
        if (current_time.hour * 60 + current_time.minute) % tfm != 0:
            return False
        c = self._cache.get(pair)
        if c is None:
            return True
        t = pd.Timestamp(current_time - self._tf).value
        i = int(np.searchsorted(c["date"], t))
        if not (i < len(c["date"]) and c["date"][i] == t and np.isfinite(c["atr_c"][i])):
            return True
        is_short = side == "short"
        sl = self._init_stop(pair, i, rate, is_short)
        return bool((sl - rate) > 0) if is_short else bool((rate - sl) > 0)

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float, proposed_stake: float,
                            min_stake: Optional[float], max_stake: float, leverage: float, entry_tag: Optional[str], side: str,
                            **kwargs) -> float:
        """Цикл 5 (e6): стейк = базовый × clip(κ · сырой множитель бара сигнала, lo, hi) — как стенд (`e_stand.size_cmd`); без сайзинга — базовый."""
        if self._sz == "off":
            return proposed_stake
        c = self._cache.get(pair)
        if c is None or c["szs"] is None:
            return proposed_stake
        t = pd.Timestamp(current_time - self._tf).value
        i = int(np.searchsorted(c["date"], t))
        if not (i < len(c["date"]) and c["date"][i] == t):
            return proposed_stake
        raw = float(c["szs"][i])
        kap, lo, hi = float(self._szp["kappa"]), float(self._szp["lo"]), float(self._szp["hi"])
        w = float(np.clip(kap * raw, lo, hi)) if np.isfinite(raw) else 1.0
        return float(min(proposed_stake * w, max_stake))

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, after_fill: bool, **kwargs) -> Optional[float]:
        """Начальный стоп с бара триггера; trail — подтягивание к подтверждённым экстремумам против сделки по закрытым барам."""
        i = self._signal_idx(pair, trade)
        if i is None:
            return None
        c = self._cache[pair]
        sgn = -1.0 if trade.is_short else 1.0
        sl = self._sl.get(trade.id)
        if sl is None:
            sl = self._init_stop(pair, i, float(trade.open_rate), trade.is_short)
            self._sl[trade.id] = sl
        if "trail" in self._tp_comps:
            k = self._closed_idx(pair, current_time)
            if k >= 0 and c["lc"][k] > i and np.isfinite(c["lv"][k]):
                lv = float(c["lv"][k])
                sl = max(sl, lv) if sgn > 0 else min(sl, lv)
                self._sl[trade.id] = sl
        if not np.isfinite(sl):
            return None
        return stoploss_from_absolute(sl, current_rate, is_short=trade.is_short, leverage=trade.leverage)

    def custom_roi(self, pair: str, trade: Trade, current_time: datetime, trade_duration: int, entry_tag: Optional[str],
                   side: str, **kwargs) -> Optional[float]:
        """Тейк — ближний из уровней узла: R-кратный от фактического начального стопа (r2 / r3), «до следующей опоры» (sup, если
        дальше входа), цикл 5 — цель E2: EMA N 4h последнего закрытого 4h-бара на баре current_time, если на баре входа средняя
        по сделке от входа (иначе — тейк 2R, как стенд)."""
        comps = [x for x in self._tp_comps if x in ("r2", "r3", "sup") or x in xc.X_E2_MA]
        if not comps:
            return None
        i = self._signal_idx(pair, trade)
        if i is None:
            return None
        c = self._cache[pair]
        sgn = -1.0 if trade.is_short else 1.0
        o = float(trade.open_rate)
        sl = self._sl.get(trade.id)
        if sl is None:
            sl = self._init_stop(pair, i, o, trade.is_short)
        lv = []
        for kind in comps:
            if kind == "sup":
                tp = float(c["sup"][i])
                if np.isfinite(tp) and sgn * (tp - o) > 0:
                    lv.append(tp)
            elif kind in ("r2", "r3"):
                lv.append(o + sgn * float(kind[1]) * abs(o - sl))
            else:
                e2 = c["e2"]
                if e2 is not None and np.isfinite(e2[i + 1]) and sgn * (e2[i + 1] - o) > 0:
                    j = int(np.searchsorted(c["date"], pd.Timestamp(current_time).value, side="right")) - 1
                    if j >= 0 and np.isfinite(e2[j]):
                        lv.append(float(e2[j]))
                else:
                    lv.append(o + sgn * 2.0 * abs(o - sl))
        if not lv:
            return None
        return float(min(trade.calc_profit_ratio(x) for x in lv))

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs) -> Optional[str]:
        """Барьер по времени (bh часов удержания); цикл 5 — правила-закрытия: условие на последнем закрытом баре ≥ бара входа."""
        bh = int(self.xs_barrier_h.value)
        if bh > 0 and current_time >= trade.open_date_utc + timedelta(hours=bh):
            return "xs_barrier"
        c = self._cache.get(pair)
        if c is None or not c["has_xr"]:
            return None
        i = self._signal_idx(pair, trade)
        if i is None:
            return None
        k = self._closed_idx(pair, current_time)
        if k >= i + 1 and c["xr"][k]:
            return "xs_rule"
        return None


class ExtremaSwingZ4h(ExtremaSwingZ):
    """Цикл 4 (бриф `agent/factory/briefs/Extrema_Swing_v4_2026-10.md` §3 w0, решение пользователя 17а): тот же исполнитель узлов Z на
    ТФ входа 4h (строка узла `…|tf=4h|…`; detail 1h). Средние 4h и дневной ATR — из баров 4h самого ряда (стенд берёт их из ресэмпла 2h
    той же пары; совпадение баров 4h-файла с ресэмплом 2h проверено в w0)."""

    timeframe = "4h"
