"""
MRRangePooled — MR-Range для dry-run bot43 (решения пользователя 07.10.2026: финалист v5–v7, плечо 10, лимит 25, каденция 30):
K2·388 + EMA3 + правило ATR % (порог по портфелю внутри бота, `MRRangeATRq`) + вход у прогноза дна — ОДНА модель XGBoost на все пары,
переобучение ВНУТРИ бота раз в C дней и порог ML по портфелю внутри бота (без файлов исследования).

Журнал: `user-data-ai/strategies/MR_Range_ML_Research.md` (записи v7c / v8). Наследует `MRRangeATRq` (не тронут) → `MRRangeBaseline` (md5 5fc41959):
исполнение (вход, стоп, средняя, EMA3, тайм-стоп, барьер, запрет перевхода) — целиком базы.

Модель (код обучения — `analytics/signals/mr_pool.py`, тот же, что `ml_pooled.py --sub-hash` исследования):
  * признаки — 15 признаков головы ext_12 (набор P@m_k2_388) `feature_lab` (8 групп, окна 2h), float32; популяция do_predict — все 70 признаков
    набора P голов T4 конечны и дата ≥ start (как дамп `pool_c30_w1h_s42`); метка — `mr_labels.head_label(ext_12)`; маска сетапа — K2·388;
  * окно s (каждые C дней с start) обучается на строках всех пар T ∈ [s − 365 д, s − 48 ч); предсказывает бары [s, s + C);
  * гейт `seek:ext_12:q` — балл (лонг: −прогноз) СТРОГО выше q-перцентиля баллов последних W событий всех пар строго раньше бара
    (`mr_gate.portfolio_threshold`); событие — сигнал правил узла (без `trade_from`) с do_predict == 1.

Бэктест: на первом `confirm_trade_entry` — walk-forward по всем окнам истории (как исследование). Dry / live: история с диска `hist_days`
(базовые индикаторы — ранг ATR % 365 д для маски), признаки — на хвосте `feat_days` (сходимость признаков ≤ 97 д, популяции ≤ 368 д — v8);
окна — текущее и предыдущие, пока не набрано W + запас событий с прогнозом (при редких событиях — до ≈ 9 окон назад, поэтому feat_days 800 и
hist_days 820: строки обучения самого старого окна ≈ 635 д назад — в зоне сошедшихся признаков и ранга ATR %); модель окна обучается один раз.
Live = бэктест с точностью до шума округления: `pierce_bb_lo_atr` (rolling std pandas) зависит от начала ряда на ~1e-6 — эмуляция v8.

    "mr": {..., "atrq": {"kind": "portfolio", "q": 0.4, "w": 100, "min": 10},
           "pool": {"gate": "seek:ext_12:0.3", "pf_window": 100, "min_events": 10, "cadence": 30, "train_days": 365,
                    "start": "2021-01-01", "wmult": 1.0, "sub": 0.25, "sub_salt": 0, "seed": 42, "carrier": "k2_388", "feat_days": 800,
                    "features": "<путь к MRRangePooled_features.json; по умолчанию — рядом со стратегией>"}}
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame

for _p in ("/home/dev/trade", "/home/dev/trade/analytics", "/freqtrade", "/freqtrade/analytics", "/freqtrade/user_data/strategies_mr", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)

from MRRangeATRq import MRRangeATRq  # noqa: E402
from analytics.signals import mr_gate  # noqa: E402
from analytics.signals import mr_labels as ml  # noqa: E402
from analytics.signals import mr_pool  # noqa: E402

logger = logging.getLogger(__name__)

FEATURE_GROUPS: List[str] = ["regime_ext", "volatility", "momentum", "trend", "changepoint", "time_features", "microstructure", "mr_geometry"]
OHLCV: List[str] = ["open", "high", "low", "close", "volume"]


class MRRangePooled(MRRangeATRq):
    """Правила MR-Range + ATR % (порог внутри бота) + вход у прогноза дна (одна модель на все пары, обучение внутри бота)."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        pl: Dict = dict(self.mr.get("pool", {}) or {})
        self.pl_on: bool = bool(pl)
        self.pl_gate: str = str(pl.get("gate", "seek:ext_12:0.3"))
        kind, heads = mr_gate.parse_spec(self.pl_gate)
        if kind != "seek" or len(heads) != 1:
            raise ValueError(f"mr.pool.gate: поддерживается только seek с одной головой ({self.pl_gate})")
        self.pl_head, self.pl_q = heads[0]
        self.pl_window: int = int(pl.get("pf_window", 100))
        self.pl_min: int = int(pl.get("min_events", mr_gate.MIN_EVENTS_DEFAULT))
        self.pl_cadence: int = int(pl.get("cadence", 30))
        self.pl_train_days: int = int(pl.get("train_days", 365))
        self.pl_start: str = str(pl.get("start", "2021-01-01"))
        self.pl_wmult: float = float(pl.get("wmult", 1.0))
        self.pl_sub: float = float(pl.get("sub", 0.25))
        self.pl_salt: int = int(pl.get("sub_salt", 0))      # соль хэша прореживания (`mr_pool.hash_uniform`); 0 — исходная
        self.pl_seed: int = int(pl.get("seed", 42))
        self.pl_threads: int = int(pl.get("threads", 1))
        self.pl_carrier: str = str(pl.get("carrier", "k2_388"))
        self.pl_feat_days: int = int(pl.get("feat_days", 800))
        self.pl_margin: int = int(pl.get("event_margin", 5))
        fpath = str(pl.get("features") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "MRRangePooled_features.json"))
        fj = json.load(open(fpath))
        self.pl_feats: List[str] = list(fj[self.pl_head])
        self.pl_dp_feats: List[str] = list(fj["dp"])
        self.pl_tf_h: int = int(pd.Timedelta(self.timeframe).total_seconds() // 3600)
        self.pl_step_ns: int = self.pl_cadence * mr_pool.DAY_NS
        self.pl_start_ns: int = pd.Timestamp(self.pl_start, tz="UTC").value
        # хранилище по парам: T, X, Y, fin, M, U, DP, EV, SIDE (массивы по барам кадра) + P (прогноз) и окна, для которых P посчитан
        self._pl_store: Dict[str, Dict] = {}
        self._pl_ver: int = 0
        self._pl_models: Dict[int, object] = {}
        self._pl_thr_key: Optional[Tuple] = None
        self._pl_thr: Tuple[np.ndarray, np.ndarray] = (np.array([], dtype=np.int64), np.array([], dtype=float))
        self._pl_full_done: bool = False
        if self.pl_on:
            logger.info(f"MR-POOL: гейт {self.pl_gate}, порог по портфелю W {self.pl_window} min {self.pl_min}, C {self.pl_cadence} д, "
                        f"окно обучения {self.pl_train_days} д, start {self.pl_start}, вес {self.pl_wmult}, sub {self.pl_sub} (соль {self.pl_salt}), сид {self.pl_seed}, "
                        f"признаков {len(self.pl_feats)} (популяция {len(self.pl_dp_feats)})")

    # ------------------------------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------------------------------
    def _pl_live(self) -> bool:
        """Dry / live (признаки — на хвосте истории, окна — только нужные)."""
        if self.dp is None:
            return False
        from freqtrade.enums import RunMode
        return self.dp.runmode in (RunMode.DRY_RUN, RunMode.LIVE)

    @staticmethod
    def _pl_build_features(ohlcv: DataFrame) -> DataFrame:
        """Сырые признаки 8 групп `feature_lab` (как `build_all_groups`, без свёртки групп): колонки `<группа>__<признак>`."""
        from feature_lab.features import regime_ext
        regime_ext.set_bpd(12)                                # окна в днях regime_ext для 2h (как кэш исследования)
        parts = []
        for name in FEATURE_GROUPS:
            mod = importlib.import_module(f"feature_lab.features.{name}")
            raw = mod.build(ohlcv)
            if raw.empty:
                continue
            raw.columns = [f"{mod.GROUP}__{c}" for c in raw.columns]
            parts.append(raw)
        return pd.concat(parts, axis=1)

    # ------------------------------------------------------------------------------------------
    # Хранилище пары (на ПОЛНОМ кадре: в dry / live — с историей с диска)
    # ------------------------------------------------------------------------------------------
    def _indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super()._indicators(dataframe, metadata)
        if self.pl_on:
            t0 = time.time()
            self._pl_update(dataframe, metadata)
            logger.info(f"MR-POOL {metadata['pair']}: хранилище обновлено за {time.time() - t0:.1f} с")
        return dataframe

    def _pl_update(self, df: DataFrame, metadata: dict) -> None:
        pair = metadata["pair"]
        idx = pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True)).as_unit("ns")
        T = idx.asi8.astype(np.int64)
        ohlcv = pd.DataFrame({c: df[c].to_numpy(dtype=float) for c in OHLCV}, index=idx)
        ohlcv.index.name = "date"
        n = len(df)
        k0 = 0
        if self._pl_live():
            k0 = int(np.searchsorted(T, T[-1] - self.pl_feat_days * mr_pool.DAY_NS))
        raw = self._pl_build_features(ohlcv.iloc[k0:])
        X = np.full((n, len(self.pl_feats)), np.nan, dtype=np.float32)
        x = raw[self.pl_feats].to_numpy(dtype=np.float32)
        x[~np.isfinite(x)] = np.nan
        X[k0:] = x
        d = raw[self.pl_dp_feats].to_numpy(dtype=np.float32)
        DP = np.zeros(n, dtype=bool)
        DP[k0:] = np.isfinite(d).all(axis=1)
        DP &= T >= self.pl_start_ns
        Y = ml.head_label(ohlcv, self.pl_head, self.timeframe).to_numpy(dtype=np.float32)
        M = ml.setup_mask(ohlcv, self.pl_carrier, self.timeframe).to_numpy(dtype=bool)
        ev_l, ev_s = self._rule_signals(df, metadata)
        self._pl_store[pair] = {
            "T": T, "X": X, "Y": Y, "fin": np.isfinite(X).all(axis=1), "M": M, "U": mr_pool.hash_uniform(pair, T, self.pl_salt),
            "DP": DP, "EV": ev_l | ev_s, "SIDE": np.where(ev_s & ~ev_l, -1, 1).astype(np.int8),
            "P": np.full(n, np.nan), "done": set(),
        }
        self._pl_ver += 1

    # ------------------------------------------------------------------------------------------
    # Окна, модели, прогнозы
    # ------------------------------------------------------------------------------------------
    def _pl_windows(self, t_ns: int) -> List[int]:
        """Окна, нужные для решения в момент t: бэктест — все с start; live — текущее и назад, пока событий с популяцией ≥ W + запас."""
        last = mr_pool.window_of(t_ns, self.pl_start, self.pl_cadence)
        if not self._pl_live():
            return list(range(self.pl_start_ns, last + 1, self.pl_step_ns))
        ev_t = np.sort(np.concatenate([st["T"][st["EV"] & st["DP"] & st["fin"] & (st["T"] < t_ns)] for st in self._pl_store.values()]))
        need = self.pl_window + self.pl_margin
        t_first = ev_t[-need] if len(ev_t) >= need else (ev_t[0] if len(ev_t) else t_ns)
        first = mr_pool.window_of(max(int(t_first), self.pl_start_ns), self.pl_start, self.pl_cadence)
        return list(range(first, last + 1, self.pl_step_ns))

    def _pl_ensure(self, t_ns: int) -> None:
        """Модели нужных окон (обучаются один раз) и прогнозы всех пар на барах этих окон."""
        wins = self._pl_windows(t_ns)
        pairs = mr_pool.pair_order(list(self._pl_store))
        for s in wins:
            if s in self._pl_models:
                continue
            t0 = time.time()
            blocks = [self._pl_store[p] for p in pairs]
            mdl, n = mr_pool.fit_window(blocks, s, self.pl_head, self.pl_train_days, self.pl_tf_h, self.pl_wmult, self.pl_sub,
                                        self.pl_seed, self.pl_threads)
            self._pl_models[s] = mdl
            logger.info(f"MR-POOL: модель окна {pd.Timestamp(s, tz='UTC').date()} — строк обучения {n}, пар {len(pairs)}, "
                        f"{time.time() - t0:.1f} с{' (мало строк — прогноза нет)' if mdl is None else ''}")
        for p in pairs:
            st = self._pl_store[p]
            for s in wins:
                if s in st["done"]:
                    continue
                rows = np.flatnonzero((st["T"] >= s) & (st["T"] < s + self.pl_step_ns) & st["fin"])
                st["P"][rows] = mr_pool.predict_rows(self._pl_models[s], st["X"], rows)
                st["done"].add(s)

    def _pl_threshold(self) -> Tuple[np.ndarray, np.ndarray]:
        """Порог по портфелю: события (сигналы правил с популяцией) всех пар и их баллы; пересчёт при изменении хранилища / прогнозов."""
        key = (self._pl_ver, len(self._pl_models), tuple(len(st["done"]) for st in self._pl_store.values()))
        if key != self._pl_thr_key:
            ts, ss = [], []
            for st in self._pl_store.values():
                ev = st["EV"] & st["DP"]
                ts.append(st["T"][ev])
                ss.append(mr_gate.head_score(self.pl_head, st["P"], st["SIDE"])[ev])
            t = np.concatenate(ts) if ts else np.array([], dtype=np.int64)
            s = np.concatenate(ss) if ss else np.array([], dtype=float)
            self._pl_thr = mr_gate.portfolio_threshold(t, s, self.pl_q, self.pl_window, self.pl_min)
            self._pl_thr_key = key
        return self._pl_thr

    def _pl_pass(self, pair: str, signal_t: pd.Timestamp) -> Tuple[Optional[bool], str]:
        """Решение гейта для сигнала пары на баре signal_t: True / False; None — нет данных (вход запрещён) + пояснение для лога."""
        st = self._pl_store.get(pair)
        if st is None:
            return None, "пары нет в хранилище"
        tn = int(pd.Timestamp(signal_t).as_unit("ns").value)
        i = int(np.searchsorted(st["T"], tn))
        if i >= len(st["T"]) or st["T"][i] != tn:
            return None, "сигнального бара нет в хранилище"
        if not st["EV"][i]:
            return None, "бар не событие правил"
        if not st["DP"][i]:
            return False, "популяция do_predict = 0"
        wl = self.config.get("exchange", {}).get("pair_whitelist") or []
        if self._pl_live() and wl and len(self._pl_store) < len(wl):
            return None, f"в хранилище {len(self._pl_store)} пар из {len(wl)} — обучение отложено"
        if self._pl_live():
            self._pl_ensure(tn)
        elif not self._pl_full_done:
            t_max = max(int(v["T"][-1]) for v in self._pl_store.values())
            t0 = time.time()
            self._pl_ensure(t_max)
            self._pl_full_done = True
            logger.info(f"MR-POOL: walk-forward бэктеста — окон {len(self._pl_models)}, {time.time() - t0:.0f} с")
        score = float(mr_gate.head_score(self.pl_head, st["P"][i:i + 1], st["SIDE"][i:i + 1])[0])
        ut, thr = self._pl_threshold()
        j = int(np.searchsorted(ut, tn))
        th = float(thr[j]) if j < len(ut) and ut[j] == tn else float("nan")
        info = f"балл {score:.4f}, порог {th:.4f}"
        if not np.isfinite(score) or not np.isfinite(th):
            return False, info + " (нет балла / порога)"
        return bool(score > th), info

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Dry / live: модели нужных окон обучаются заранее (ошибка обучения видна сразу, вход не ждёт обучения). Только когда в хранилище
        всех пар уже есть бар, закрывшийся в начале текущего окна (s − ТФ): иначе у строки s − 48 ч − ТФ нет метки, а в исследовании она есть."""
        super().bot_loop_start(current_time=current_time, **kwargs)
        if not (self.pl_on and self._pl_live() and self._pl_store):
            return
        wl = self.config.get("exchange", {}).get("pair_whitelist") or []
        if wl and len(self._pl_store) < len(wl):
            return
        tn = int(pd.Timestamp(current_time).tz_convert("UTC").as_unit("ns").value) if pd.Timestamp(current_time).tzinfo else \
            int(pd.Timestamp(current_time, tz="UTC").as_unit("ns").value)
        s = mr_pool.window_of(tn, self.pl_start, self.pl_cadence)
        if s in self._pl_models:
            return
        last = min(int(st["T"][-1]) for st in self._pl_store.values())
        if last < s - self._tf_sec() * 10 ** 9:
            return
        t0 = time.time()
        self._pl_ensure(tn)
        logger.info(f"MR-POOL: модели окон обучены заранее — окно {pd.Timestamp(s, tz='UTC').date()}, всего моделей {len(self._pl_models)}, "
                    f"{time.time() - t0:.0f} с")

    # ------------------------------------------------------------------------------------------
    # Вход
    # ------------------------------------------------------------------------------------------
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if not super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
            return False
        if not self.pl_on:
            return True
        signal_bar = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())   # сигнальный бар = бар перед баром входа
        ok, info = self._pl_pass(pair, signal_bar)
        if ok is None:
            logger.info(f"MR-POOL {pair}: сигнал {signal_bar} — {info}, вход запрещён")
            return False
        logger.info(f"MR-POOL {pair}: сигнал {signal_bar} {'прошёл' if ok else 'отсеян'} гейтом {self.pl_gate} ({info})")
        return ok
