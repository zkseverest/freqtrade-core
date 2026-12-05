"""
GridRangeP5ML — движок `GridRangeP5` (bot52: F1а-фин) + ML-вето входа по сторонам с МОДЕЛЬЮ XGBoost В БОТЕ (фабрика Grid_1h4h_P7, цикл 3, бриф
`agent/factory/briefs/Grid_1h4h_P7_2026-10.md` §2.7 п. 1, §2.4; образец — `GridRangePooled` bot51: модель на все пары на голову, обучение окон внутри бота, гейт по портфелю
внутри, решение в `confirm_trade_entry`). Ключ `grid.ml` = "none" (по умолчанию) — код `GridRangeP5` без изменений (регрессия «ключ выкл. = K4b побайтно»).

Секция grid:
  "ml": "vetoL:extw12:0.4+vetoS:extw12:0.4[@pf100,m10]"   атомы сторон как у стенда `ge_stand.py`: вето сигналов своей стороны (vetoB — обеих), порог — квантиль q баллов последних pf
                                                          событий портфеля ЭТОЙ стороны строго раньше момента; вход, если балл строго выше порога, либо балла / порога нет;
  "ml_src": "pool" | "file:<каталог дампа>"               pool — модель в боте; file — прогнозы дампа стенда (`pred_h/<id>`: do_predict, &-<голова>) — только промежуточная сверка;
  "ml_out": "<путь .feather>"                             события портфеля: пара, время, сторона, баллы, порог, допуск (сверка с дампом и стендом);
  "pool": {"features": {"<голова>": [... набор, side — сторона сетапа ±1]}, "cadence": 30, "train_days": 365, "start": "2021-07-01", "min_rows": 200, "seed": 42,
           "threads": 4, "end": "2026-10-16", "train_pop": "setups" | "nowidth", "train_from": "2021-01-01"}   популяция обучения: события узла (а) или сигналы узла
           без фильтра ширины области va_w_min (б, f1anw исследования; события — их подмножество, прогноз события = прогноз его строки обучения); строки обучения — с train_from
           (начало меток исследования).
Модель (`analytics/runs/grid_range/ge_botml.py` — одна точка истины с офлайн-сверкой `ge_botml_check.py`): строки — сигнальные бары узла без ML по всей истории кадра
(enter_long / enter_short без trade_from — те же события, что у порога гейта стенда), признаки — по свечам бота теми же функциями, что кэш исследования, метка головы —
формула `ge_labels.py`; walk-forward `ge_pool.walk_forward` (окна `mr_pool`, purge 98 ч, `fit_window` + TRAIN_PARAMS, сид, минимум строк окна). do_predict — дата ≥ start.
Бэктест: на первом `confirm_trade_entry` (все пары уже рассчитаны) — обучение всех окон, прогнозы, пороги и допуски всех событий. Dry / live — не реализовано (dry-run в
цикле 3 запрещён): в этих режимах при включённом ML — ошибка при старте.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade

for _p in ("/home/dev/trade", "/home/dev/trade/analytics", "/home/dev/trade/analytics/runs/grid_range", "/freqtrade", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)
sys.modules.pop("GridRangeP5", None)

from GridRangeP5 import GridRangeP5  # noqa: E402

logger = logging.getLogger(__name__)


class GridRangeP5ML(GridRangeP5):
    """GridRangeP5 + ML-вето входа по сторонам (модель XGBoost в боте или прогнозы дампа — сверка)."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.ml_spec: str = str(self.g.get("ml") or "none")
        self.ml_on: bool = self.ml_spec != "none"
        self.ml_src: str = str(self.g.get("ml_src") or "pool")
        self.ml_out: str = str(self.g.get("ml_out") or "")
        pl: Dict = dict(self.g.get("pool", {}) or {})
        self.pl_feats: Dict[str, List[str]] = {h: list(v) for h, v in dict(pl.get("features", {})).items()}
        self.pl_cadence: int = int(pl.get("cadence", 30))
        self.pl_train_days: int = int(pl.get("train_days", 365))
        self.pl_start: str = str(pl.get("start", "2021-07-01"))
        self.pl_end: str = str(pl.get("end", "2026-10-16"))
        self.pl_min_rows: int = int(pl.get("min_rows", 200))
        self.pl_seed: int = int(pl.get("seed", 42))
        self.pl_threads: int = int(pl.get("threads", 4))
        # строки обучения не раньше train_from (метки исследования out/e_lab — с 2021-01-01; кадр бэктеста с прогревом начинается 2020-09 — иначе окна 2021-07 … 2022-01
        # обучались бы на строках 2020 г. и прогноз 2021Q3–2022Q1 расходился бы с дампом стенда, e·32 M4b v1)
        self.pl_train_from_ns: int = pd.Timestamp(str(pl.get("train_from", "2021-01-01")), tz="UTC").value
        self.pl_train_pop: str = str(pl.get("train_pop", "setups"))    # setups — события узла (а); nowidth — сигналы узла без фильтра ширины области (б, f1anw)
        if self.pl_train_pop not in ("setups", "nowidth"):
            raise ValueError(f"GRID-ML: pool.train_pop {self.pl_train_pop} — setups | nowidth")
        self._ml_store: Dict[str, Dict] = {}
        self._ml_allow: Optional[Dict[str, Dict[int, bool]]] = None
        self._ml_stat: Dict[str, int] = {"pass": 0, "veto": 0, "miss": 0}
        if self.ml_on:
            import ge_botml as gb
            self.ml_atoms, self.ml_opt = gb.parse_atoms(self.ml_spec)
            self.ml_heads: List[str] = list(dict.fromkeys(h for _, h, _ in self.ml_atoms))
            if self.ml_src == "pool":
                miss = [h for h in self.ml_heads if h not in self.pl_feats or h not in gb.LABELS]
                if miss:
                    raise ValueError(f"GRID-ML: для голов {miss} нет набора признаков (grid.pool.features) или формулы метки (ge_botml.LABELS)")
            elif not self.ml_src.startswith("file:"):
                raise ValueError(f"GRID-ML: ml_src {self.ml_src} — pool | file:<каталог>")
            logger.info(f"GRID-ML: {self.ml_spec}, источник {self.ml_src}, головы {self.ml_heads}, pf {self.ml_opt['pf']}, мин. событий {self.ml_opt['min_events']}, "
                        f"окна C {self.pl_cadence} д / {self.pl_train_days} д с {self.pl_start}, мин. строк {self.pl_min_rows}, сид {self.pl_seed}")

    # ------------------------------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _short(pair: str) -> str:
        """BTC/USDT:USDT → BTC (имя пары исследования; порядок строк обучения — `mr_pool.pair_order` по этому имени)."""
        return pair.split("/")[0]

    def _ml_live(self) -> bool:
        if self.dp is None:
            return False
        from freqtrade.enums import RunMode
        return self.dp.runmode in (RunMode.DRY_RUN, RunMode.LIVE)

    def bot_start(self, **kwargs) -> None:
        if self.ml_on and self._ml_live():
            raise RuntimeError("GRID-ML: модель в боте реализована только для бэктеста (dry-run в цикле 3 запрещён)")

    # ------------------------------------------------------------------------------------------
    # Сигналы: события порога — сигналы узла без ML по всей истории кадра; trade_from — после
    # ------------------------------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if not self.ml_on or dataframe.empty:
            return super().populate_entry_trend(dataframe, metadata)
        tf0 = self.g.get("trade_from")
        self.g["trade_from"] = None
        tr_masks = None
        try:
            if self.ml_src == "pool" and self.pl_train_pop == "nowidth":   # популяция (б): сигналы узла без фильтра ширины области (f1anw исследования)
                vw0 = self.g.get("va_w_min")
                self.g["va_w_min"] = 0.0
                try:
                    tmp = super().populate_entry_trend(dataframe.copy(), metadata)
                finally:
                    self.g["va_w_min"] = vw0
                tr_masks = ((tmp["enter_long"] == 1).to_numpy(), (tmp["enter_short"] == 1).to_numpy())
            dataframe = super().populate_entry_trend(dataframe, metadata)
        finally:
            self.g["trade_from"] = tf0
        self._ml_collect(dataframe, metadata["pair"], tr_masks)
        if tf0:
            pre = dataframe["date"] < pd.Timestamp(tf0, tz="UTC")
            dataframe.loc[pre, "enter_long"] = 0
            dataframe.loc[pre, "enter_short"] = 0
            dataframe.loc[pre, "enter_tag"] = None
        return dataframe

    def _ml_collect(self, df: DataFrame, pair: str, tr_masks=None) -> None:
        """Хранилище пары: события (время, сторона); pool — признаки и метки голов на строках обучения (события или, при train_pop nowidth, сигналы без фильтра
        ширины — tr_masks; события — их подмножество), file — прогнозы дампа на событиях."""
        import ge_botml as gb
        t0 = time.time()
        p = self._short(pair)
        idx = pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True)).as_unit("ns")
        el, es = (df["enter_long"] == 1).to_numpy(), (df["enter_short"] == 1).to_numpy()
        ev_rows = np.flatnonzero(el | es)
        ev_side = np.where(es[ev_rows] & ~el[ev_rows], -1, 1).astype(np.int8)
        st: Dict = {"T": idx.asi8[ev_rows].astype(np.int64), "side": ev_side}
        if tr_masks is not None:
            tl, ts = tr_masks
            rows = np.flatnonzero(tl | ts)
            side = np.where(ts[rows] & ~tl[rows], -1, 1).astype(np.int8)
            miss = np.setdiff1d(ev_rows, rows)
            if len(miss):
                logger.warning(f"GRID-ML {p}: {len(miss)} событий вне популяции обучения nowidth — их прогноз NaN (вход по правилам)")
        else:
            rows, side = ev_rows, ev_side
        if self.ml_src == "pool":
            keep = idx.asi8[rows] >= self.pl_train_from_ns
            rows, side = rows[keep], side[keep]
        T = idx.asi8[rows].astype(np.int64)
        st["T_tr"] = T
        if self.ml_src == "pool":
            ohlcv = pd.DataFrame({c: df[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close", "volume")}, index=idx)
            ohlcv.index.name = "date"
            allf = list(dict.fromkeys(f for h in self.ml_heads for f in self.pl_feats[h]))
            dd = str(self.config.get("datadir") or "/freqtrade/user_data/data/binance").rstrip("/")   # freqtrade: datadir = <user_data>/data/<биржа>
            root = dd if os.path.isdir(os.path.join(dd, "indices")) else os.path.dirname(dd)
            ixt = gb.read_ix_pairs(os.path.join(root, "indices"), p, allf)   # ix_* — таблица индексов, как исследование (пересчёт от MAJ float32 — Δ до 7e-5)
            maj = None
            fund = None
            if any(f.startswith("fund__") for f in allf):
                fp = next((x for x in (os.path.join(dd, "futures", f"{p}_USDT_USDT-1h-funding_rate.feather"),
                                       os.path.join(dd, "binance", "futures", f"{p}_USDT_USDT-1h-funding_rate.feather")) if os.path.exists(x)), "")
                fund = pd.read_feather(fp) if fp else None
                if fund is None:
                    logger.warning(f"GRID-ML {p}: нет файла фандинга 1h — признаки fund__ NaN")
            X = gb.build_features(ohlcv, allf, maj=maj, fund=fund, ix_table=ixt)
            st["feats"] = allf
            st["X"] = np.column_stack([side.astype(np.float32) if f == "side" else X[f].to_numpy(dtype=np.float32)[rows] for f in allf]) if len(rows) else \
                np.zeros((0, len(allf)), dtype=np.float32)
            st["Y"] = {h: gb.LABELS[h](ohlcv["high"].to_numpy(dtype=float), ohlcv["low"].to_numpy(dtype=float), rows, side) for h in self.ml_heads}
        else:
            fp = os.path.join(self.ml_src[5:], f"{p}.feather")
            d = pd.read_feather(fp)
            d["date"] = pd.to_datetime(d["date"], utc=True)
            d = d.set_index("date").reindex(pd.DatetimeIndex(T, tz="UTC"))
            st["dp"] = (d["do_predict"].to_numpy(dtype=float) == 1.0)
            st["P"] = {h: d[f"&-{h}"].to_numpy(dtype=float) for h in self.ml_heads}
        self._ml_store[p] = st
        self._ml_allow = None
        logger.info(f"GRID-ML {p}: событий {len(ev_rows)} (лонг {int((ev_side == 1).sum())}, шорт {int((ev_side == -1).sum())}), строк обучения {len(rows)} "
                    f"({self.pl_train_pop if self.ml_src == 'pool' else 'file'}), {time.time() - t0:.1f} с")

    # ------------------------------------------------------------------------------------------
    # Модель, пороги, допуски — один раз на бэктест (все пары рассчитаны)
    # ------------------------------------------------------------------------------------------
    def _ml_compute(self) -> None:
        import ge_botml as gb
        from analytics.signals import mr_pool
        t0 = time.time()
        pairs = mr_pool.pair_order(list(self._ml_store))
        start_ns = pd.Timestamp(self.pl_start, tz="UTC").value
        if self.ml_src == "pool":
            import ge_pool as gp
            mr_pool.MIN_TRAIN_ROWS = self.pl_min_rows
            allf = self._ml_store[pairs[0]]["feats"]
            blocks = [{"pair": p, "T": self._ml_store[p]["T_tr"], "X": self._ml_store[p]["X"], "Y": self._ml_store[p]["Y"]} for p in pairs]
            wf = gp.walk_forward(blocks, allf, {h: self.pl_feats[h] for h in self.ml_heads}, self.ml_heads, self.pl_start, self.pl_end, self.pl_cadence,
                                 self.pl_train_days, self.pl_seed, self.pl_threads)
            for p in pairs:
                st = self._ml_store[p]
                Ttr, Tev = st["T_tr"], st["T"]
                pos = np.clip(np.searchsorted(Ttr, Tev), 0, max(len(Ttr) - 1, 0))
                hit = (Ttr[pos] == Tev) if len(Ttr) else np.zeros(len(Tev), dtype=bool)
                st["P_tr"] = wf["P"][p]                                    # прогнозы на строках обучения (сверка с дампом)
                st["P"] = {h: np.where(hit, np.asarray(wf["P"][p][h], dtype=float)[pos] if len(Ttr) else np.nan, np.nan) for h in self.ml_heads}
                st["dp"] = Tev >= start_ns
            logger.info(f"GRID-ML: walk-forward в боте — окон {wf['windows']}, с моделью {sum(1 for r in wf['log'] if r[3])} (голов {len(self.ml_heads)}), "
                        f"{time.time() - t0:.0f} с")
        parts = []
        for p in pairs:
            st = self._ml_store[p]
            m = st["dp"]
            d = pd.DataFrame({"pair": p, "t": st["T"][m], "side": st["side"][m]})
            for h in self.ml_heads:
                d[h] = np.asarray(st["P"][h], dtype=float)[m]
            parts.append(d)
        ev = pd.concat(parts, ignore_index=True).sort_values(["t", "pair"], kind="stable").reset_index(drop=True)
        ok = gb.side_gate(ev["t"].to_numpy(dtype=np.int64), ev["side"].to_numpy(), {h: ev[h].to_numpy(dtype=float) for h in self.ml_heads},
                          self.ml_atoms, int(self.ml_opt["pf"]), int(self.ml_opt["min_events"]))
        ev["ok"] = ok
        self._ml_allow = {p: {} for p in pairs}
        for p, t, o in zip(ev["pair"].to_numpy(), ev["t"].to_numpy(dtype=np.int64), ok):
            self._ml_allow[p][int(t)] = bool(o)
        for p in pairs:                                                    # события вне do_predict (до start) — вход запрещён (стенд: ok = dp & …)
            st = self._ml_store[p]
            for t in st["T"][~st["dp"]]:
                self._ml_allow[p][int(t)] = False
        yrs = pd.DatetimeIndex(ev["t"].to_numpy(dtype=np.int64), tz="UTC").year
        summ = {int(y): [int(((yrs == y) & (ev["side"] == s)).sum()) for s in (1, -1)] + [int(((yrs == y) & (ev["side"] == s) & ~ev["ok"]).sum()) for s in (1, -1)]
                for y in sorted(set(yrs))}
        logger.info(f"GRID-ML: событий портфеля {len(ev)}, вето {int((~ok).sum())}; по годам [лонг, шорт, вето лонг, вето шорт]: {json.dumps(summ)}; {time.time() - t0:.0f} с")
        if self.ml_out:
            ev.to_feather(self.ml_out)
            logger.info(f"GRID-ML: события → {self.ml_out}")

    def _ml_pass(self, pair: str, current_time: datetime, side: str) -> bool:
        if self._ml_allow is None:
            self._ml_compute()
        p = self._short(pair)
        sig = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())
        v = self._ml_allow.get(p, {}).get(int(sig.value))
        if v is None:                                                      # сигнальный бар не событие (не ожидается) — вход по правилам опоры, счётчик для сверки
            self._ml_stat["miss"] += 1
            logger.info(f"GRID-ML {p}: сигнальный бар {sig} не найден среди событий — вход по правилам")
            return True
        self._ml_stat["pass" if v else "veto"] += 1
        if (self._ml_stat["pass"] + self._ml_stat["veto"]) % 200 == 0:
            logger.info(f"GRID-ML: решений гейта — допуск {self._ml_stat['pass']}, вето {self._ml_stat['veto']}, вне событий {self._ml_stat['miss']}")
        return v

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if not self.ml_on:
            return super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs)
        if Trade.get_trades_proxy(pair=pair, is_open=True):
            return True                                                    # докупка решётки — без гейта (правила adjust_trade_position)
        if not super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
            return False
        return self._ml_pass(pair, current_time, side)
