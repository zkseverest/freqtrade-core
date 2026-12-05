"""
GridRangePredFile — Grid-Range ступень M, программа m2 (бриф `agent/factory/briefs/Grid_Range_ML_2026-10.md` §9.1): ML-гейт и правила `ref_*` по ГОТОВЫМ
предсказаниям из файла (одна модель на все пары `gl_pooled.py`, сводный дамп `gl_m2_dump.py`), без FreqAI. Журнал: `user-data-ai/strategies/Grid_Range_ML_Research.md`.

Наследует `GridRangeBaseline` (md5 dcf90df1, не тронут): индикаторы, сигналы и исполнение (вход, решётка, стоп, выход, барьер, запрет перевхода) — целиком базы.
  * секция `grid`: `ml` — спецификация гейта стенда `grid_stand.py` (`<атомы grid_gate через +>[@pfN,wN,mN]`, по умолчанию pf100); `ml_pred_dir` — дамп формата FreqAI
    (`<пара>.feather`: date, do_predict, &-<голова>, ref_*), склейка по date, нет файла → do_predict 0; `ml_pf_events` — файл событий порога по портфелю стенда
    (`out/_pf/<ключ>.feather`, ключ `grid_stand.pf_key` того же узла и дампа);
  * гейт — `grid_gate.gate_mask` (тот же код, что у стенда); события порога — сигналы узла без окна `trade_from` на популяции do_predict == 1; порог по портфелю —
    `mr_gate.portfolio_threshold` по файлу событий (последние N событий всех пар строго раньше бара, минимум 10 — причинно); сигнал, которого нет среди событий файла,
    порога не имеет и не допускается (как в стенде);
  * `ml none` — движок = `GridRangeBaseline` бит-в-бит (дамп не читается, сигналы не меняются); `base_dp` — сигналы на популяции do_predict == 1;
  * узлы m2 — классы-наследники с атрибутом `NODE` (`GridM2Nodes.py`): параметры узла по умолчанию, секция `grid` конфига поверх (у вьюера FreqUI секции `grid` нет);
  * вьюер FreqUI (RunMode.WEBSERVER, ошибки #38 / #38b): ТФ индикаторов — по шагу дат кадра (в конфиге вьюера 1h, данные 2h); дамп и события — запасной каталог
    `grid_m2/{pred,_pf}/` рядом с файлом стратегии.
Метки времени порога — в наносекундах (`as_unit("ns")`: кадр freqtrade хранит date в ms — урок bot42).
"""
from __future__ import annotations

import copy
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame

for _p in ("/home/dev/trade", "/freqtrade", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)

from GridRangeBaseline import GridRangeBaseline  # noqa: E402
from analytics.signals import grid_gate  # noqa: E402
from analytics.signals import grid_range as gc  # noqa: E402
from analytics.signals import mr_core as mc  # noqa: E402

logger = logging.getLogger(__name__)

PF_DEFAULT = 100                          # порог по портфелю по умолчанию (как `grid_stand.PF_DEFAULT`)
PLOT_BOOL = ("in_va", "pin_l", "pin_s")   # булевы колонки графика → 0 / 1 (FreqUI рисует числа)

# График FreqUI (решение пользователя 14.10, m2): лента Боллинджера, средняя SMA20, область стоимости; ранг ATR %, «внутри области», пин-бары, ATR %
PLOT_BASE: Dict = {
    "main_plot": {"g_bb_up": {"color": "#6fa8dc"}, "g_bb_lo": {"color": "#6fa8dc"}, "g_mean": {"color": "#ff8c00"},
                  "g_val": {"color": "#93c47d"}, "g_vah": {"color": "#e06666"}, "g_poc": {"color": "#c080ff"}},
    "subplots": {"vol_rank_365": {"vol_rank_365": {"color": "#c04040"}},
                 "in_va": {"in_va": {"color": "#40a040", "type": "bar"}},
                 "pin_l / pin_s": {"pin_l": {"color": "#00a000", "type": "bar"}, "pin_s": {"color": "#c00000", "type": "bar"}},
                 "atr_pct": {"atr_pct": {"color": "#808000"}}},
}


def plot_with(cols: List[str]) -> Dict:
    """plot_config базы + подграфик «ml» с колонками гейта узла (головы `&-…` и правила `ref_…`)."""
    pc = copy.deepcopy(PLOT_BASE)
    if cols:
        palette = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
        pc["subplots"]["ml"] = {c: {"color": palette[k % len(palette)]} for k, c in enumerate(cols)}
    return pc


def parse_ml(ml: str) -> Tuple[str, Dict]:
    """'veto:mae_13:0.3+veto:ref_volrank:0.3@pf100' → (спецификация grid_gate, опции порога {window, min_events, pf}) — семантика `grid_stand.parse_ml`."""
    spec, _, opt = ml.partition("@")
    o = {"window": grid_gate.WINDOW_DEFAULT, "min_events": grid_gate.MIN_EVENTS_DEFAULT, "pf": PF_DEFAULT}
    for tok in (opt.split(",") if opt else []):
        if tok.startswith("pf"):
            o["pf"] = int(tok[2:])
        elif tok.startswith("w"):
            o["window"] = int(tok[1:])
            o["pf"] = 0
        elif tok.startswith("m"):
            o["min_events"] = int(tok[1:])
        else:
            raise ValueError(f"grid.ml: неизвестная опция порога {tok} в {ml}")
    grid_gate.parse_spec(spec)                                     # проверка синтаксиса
    return spec, o


class GridRangePredFile(GridRangeBaseline):
    """Правила Grid-Range + ML-гейт / правила ref_* по предсказаниям из файла (объединённая модель) и порогу по портфелю из файла событий стенда."""

    NODE: Dict = {}                       # параметры узла по умолчанию (классы GridM2_<№>); секция grid конфига — поверх
    plot_config = plot_with([])

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        if self.NODE:
            g: Dict = {**gc.DEFAULTS, **self.EXEC_DEFAULTS, **self.NODE, **dict(config.get("grid", {}))}
            if g.get("side") and g["side"] != "both":           # синонимы — как в GridRangeBaseline.__init__
                g["sides"] = g["side"]
            if g["add_mode"] == "edge":
                g["level_mode"] = "edge"
            if g["base_exit"] == "ema3":
                g["xf"] = 3
            self.g = g
        self.ml_spec, self.ml_opt = parse_ml(str(self.g.get("ml") or "none"))
        self.pred_dir: str = self._resolve(str(self.g.get("ml_pred_dir") or ""), "pred")
        self.pf_events: str = self._resolve(str(self.g.get("ml_pf_events") or ""), "_pf")
        self._pf_cache: Dict = {}

    @staticmethod
    def _resolve(path: str, sub: str) -> str:
        """Путь из конфига; если его нет (вьюер FreqUI) — `grid_m2/<sub>/<имя>` рядом с файлом стратегии."""
        if not path or os.path.exists(path):
            return path
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid_m2", sub, os.path.basename(path.rstrip("/")))
        return alt if os.path.exists(alt) else path

    def _is_webserver(self) -> bool:
        if self.dp is None:
            return False
        from freqtrade.enums import RunMode
        return self.dp.runmode == RunMode.WEBSERVER

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """База; во вьюере FreqUI (WEBSERVER) кадр сокращается до свечей, сигналов и колонок графика: `/pair_history` отдаёт все колонки
        (173 колонки × 25 тыс. свечей ≈ 49 МБ JSON на пару → график строится десятки секунд). На бэктест и торговлю не влияет."""
        dataframe = super().populate_exit_trend(dataframe, metadata)
        if not self._is_webserver():
            return dataframe
        keep = {"date", "open", "high", "low", "close", "volume", "enter_long", "enter_short", "exit_long", "exit_short", "enter_tag", "exit_tag",
                "do_predict"}
        pc = self.plot_config or {}
        keep |= set((pc.get("main_plot") or {}).keys())
        for sub in (pc.get("subplots") or {}).values():
            keep |= set(sub.keys())
        return dataframe[[c for c in dataframe.columns if c in keep]]

    def _fix_tf_webserver(self, dataframe: DataFrame) -> None:
        """Вьюер FreqUI: ТФ стратегии берётся из конфига вьюера (1h), а данные графика — 2h → ТФ индикаторов по шагу дат кадра."""
        if self.dp is None or len(dataframe) < 3:
            return
        from freqtrade.enums import RunMode
        if self.dp.runmode != RunMode.WEBSERVER:
            return
        step = pd.Series(pd.to_datetime(dataframe["date"])).diff().median()
        sec = int(step.total_seconds()) if pd.notna(step) else 0
        tf = f"{sec // 3600}h" if sec > 0 and sec % 3600 == 0 else ""
        if tf in mc.TF_HOURS and tf != self.timeframe:
            logger.info("GRID-PF вьюер: ТФ индикаторов %s → %s (по данным)", self.timeframe, tf)
            self.timeframe = tf

    # ------------------------------------------------------------------------------------------
    # Индикаторы + предсказания из файла
    # ------------------------------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        self._fix_tf_webserver(dataframe)
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe
        for c in PLOT_BOOL:
            if c in dataframe.columns:
                dataframe[c] = dataframe[c].astype(float)
        if self.ml_spec == "none":
            return dataframe
        path = os.path.join(self.pred_dir, f"{metadata['pair'].split('/')[0]}.feather")
        if not os.path.exists(path):
            dataframe["do_predict"] = 0.0
            logger.warning(f"GRID-PF {metadata['pair']}: нет файла предсказаний {path} — do_predict 0")
            return dataframe
        pdf = pd.read_feather(path)
        cols = ["date", "do_predict"] + [c for c in pdf.columns if c.startswith("&-") or c.startswith("ref_")]
        pdf = pdf[cols].copy()
        pdf["date"] = pd.to_datetime(pdf["date"], utc=True).astype(dataframe["date"].dtype)
        pdf = pdf.drop_duplicates("date")
        out = dataframe.merge(pdf, on="date", how="left")
        out["do_predict"] = out["do_predict"].fillna(0.0)
        out.index = dataframe.index
        logger.info(f"GRID-PF {metadata['pair']}: предсказаний do_predict=1 — {int((out['do_predict'] == 1).sum())} из {len(out)}")
        return out

    def _pf_threshold(self, dates: pd.Series, head: str, q: float) -> np.ndarray:
        """Порог по портфелю на барах кадра (в моменты событий файла; прочие бары — NaN), метки в нс."""
        if "ev" not in self._pf_cache:
            if not self.pf_events or not os.path.exists(self.pf_events):
                raise RuntimeError(f"GRID-PF: нет файла событий порога по портфелю {self.pf_events}")
            ev = pd.read_feather(self.pf_events)
            # метки событий стенда — `DatetimeIndex.asi8` в разрешении индекса стенда (pandas выводит s / ms / us / ns по данным) → приводим к нс
            # по порядку величины (2020-е: нс ≈ 1.6e18); сдвиг масштаба одинаков для всех событий — порядок и «строго раньше» сохраняются
            t = ev["t"].to_numpy(dtype=np.int64)
            med = float(np.median(t)) if len(t) else 1e18
            mult = 1 if med > 1e17 else (1_000 if med > 1e14 else (1_000_000 if med > 1e11 else 1_000_000_000))
            ev["t"] = t * mult
            self._pf_cache["ev"] = ev
            logger.info(f"GRID-PF: события порога {os.path.basename(self.pf_events)} — {len(ev)}, метки × {mult} → нс")
        k = (head, float(q))
        if k not in self._pf_cache:
            ev = self._pf_cache["ev"]
            if head not in ev.columns:
                raise KeyError(f"GRID-PF: нет головы {head} в {self.pf_events}")
            self._pf_cache[k] = grid_gate.portfolio_threshold(ev["t"].to_numpy(), ev[head].to_numpy(dtype=float), q, self.ml_opt["pf"],
                                                              self.ml_opt["min_events"])
        ut, thr = self._pf_cache[k]
        bt = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns").asi8
        out = np.full(len(bt), np.nan)
        if len(ut):
            pos = np.clip(np.searchsorted(ut, bt), 0, len(ut) - 1)
            hit = ut[pos] == bt
            out[hit] = thr[pos[hit]]
        return out

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if self.ml_spec == "none":
            return super().populate_entry_trend(dataframe, metadata)
        if dataframe.empty or "do_predict" not in dataframe.columns:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe
        trade_from = self.g.get("trade_from")
        self.g["trade_from"] = None                       # события порога — сигналы узла на всей истории кадра
        try:
            dataframe = super().populate_entry_trend(dataframe, metadata)
        finally:
            self.g["trade_from"] = trade_from
        ev_l = dataframe["enter_long"].to_numpy() == 1
        ev_s = dataframe["enter_short"].to_numpy() == 1
        preds: Dict[str, np.ndarray] = {}
        for c in dataframe.columns:
            if c.startswith("&-"):
                preds[c[2:]] = dataframe[c].to_numpy(dtype=float)
            elif c.startswith("ref_"):
                v = dataframe[c].to_numpy(dtype=float)
                preds[c] = v
                preds["n" + c] = -v
        dp = dataframe["do_predict"].to_numpy(dtype=float)
        thr_ext: Optional[Dict] = None
        heads = grid_gate.quantile_heads(self.ml_spec)
        if self.ml_opt["pf"] > 0 and heads:
            thr_ext = {(h, q): self._pf_threshold(dataframe["date"], h, q) for h, q in heads}
        if thr_ext:
            is_ev = (ev_l | ev_s) & (dp == 1.0)
            hit = int((is_ev & np.isfinite(next(iter(thr_ext.values())))).sum())
            logger.info(f"GRID-PF {metadata.get('pair')}: событий узла на популяции {int(is_ev.sum())}, с порогом из файла {hit}")
        ok = grid_gate.gate_mask(self.ml_spec, preds, ev_l, ev_s, dp, window=self.ml_opt["window"], min_events=self.ml_opt["min_events"],
                                 thr_ext=thr_ext)
        if trade_from:
            ok &= (dataframe["date"] >= pd.Timestamp(trade_from, tz="UTC")).to_numpy()
        dataframe.loc[~(ev_l & ok), "enter_long"] = 0
        dataframe.loc[~(ev_s & ok), "enter_short"] = 0
        drop = ~((dataframe["enter_long"] == 1) | (dataframe["enter_short"] == 1))
        if "enter_tag" in dataframe.columns:
            dataframe.loc[drop, "enter_tag"] = None
        logger.info(f"GRID-PF {metadata.get('pair')}: гейт {self.ml_spec} (pf {self.ml_opt['pf']}) — сигналов правил {int(ev_l.sum() + ev_s.sum())}, "
                    f"после гейта и окна {int((~drop).sum())}")
        return dataframe
