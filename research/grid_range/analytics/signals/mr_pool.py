"""
mr_pool — ОДНА модель на все пары ветки MR-Range (вход у прогноза дна): общий код обучения для исследования (`analytics/runs/mr_range/ml_pooled.py
--sub-hash`) и бота (`strategies_mr/MRRangePooled.py`). Единая точка истины, как `analytics/signals/<паттерн>.py`: окно обучения, отбор строк,
веса, прореживание, параметры XGBoost — одна функция, поэтому модель бота = модель исследования бит-в-бит при тех же данных.

Схема (как `ml_pooled.py`, бриф `agent/factory/briefs/MR_Range_ML_2026-10.md` §9.4 E):
  * окна переобучения — каждые C дней с даты start (UTC 00:00); окно s предсказывает бары [s, s + C);
  * строки обучения окна s — бары ВСЕХ пар (пары по возрастанию имени, внутри пары — по времени) с T ∈ [s − train_days, s − purge),
    метка и все признаки головы конечны; бары сетапа (маска) — вес wmult, прочие — только если u < sub, вес 1 / sub;
  * u — равномерное [0, 1) из ХЭША (пара, время бара) (splitmix64): не зависит от раскладки строк и длины истории — в боте и в
    исследовании одинаково (прежний вариант `ml_pooled.py` брал u по номеру строки кэша — в live так нельзя);
  * purge = горизонт метки (ext_O — 2·O баров): метки строк обучения не заглядывают в окно предсказания.
"""
from __future__ import annotations

import zlib
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

TRAIN_PARAMS: Dict = {"n_estimators": 400, "learning_rate": 0.02, "max_depth": 6, "min_child_weight": 10, "subsample": 0.7,
                      "colsample_bytree": 0.7, "gamma": 0, "reg_alpha": 0.5, "reg_lambda": 2.0, "tree_method": "hist", "verbosity": 0}
MIN_TRAIN_ROWS: int = 500
DAY_NS: int = 86400 * 10 ** 9

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def pair_base(pair: str) -> str:
    """'BTC/USDT:USDT' → 'BTC' (имя пары в исследовании)."""
    return pair.split("/")[0]


def hash_uniform(pair: str, t_ns: np.ndarray, salt: int = 0) -> np.ndarray:
    """Равномерное [0, 1) по (пара, время бара в нс UTC) — splitmix64 от (время XOR crc32(пара[:соль]) · φ); salt 0 — исходный вариант,
    другая соль — другая (независимая) выборка прочих баров (оценка разброса от выборки, v8)."""
    t = np.asarray(t_ns, dtype=np.int64).astype(np.uint64)
    name = pair_base(pair) if int(salt) == 0 else f"{pair_base(pair)}:{int(salt)}"
    with np.errstate(over="ignore"):
        key = np.uint64(zlib.crc32(name.encode())) * _GOLD
        x = (t ^ key) + _GOLD
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def purge_bars(head: str) -> int:
    """Горизонт метки головы в барах ТФ (ext_O — 2·O; mae_H — H)."""
    kind, _, par = head.partition("_")
    if kind == "ext":
        return 2 * int(par)
    if kind in ("mae", "maes", "pa"):
        return int(par)
    raise ValueError(f"mr_pool: purge для головы {head} не задан")


def window_starts(start: str, end: pd.Timestamp, cadence: int) -> pd.DatetimeIndex:
    """Даты начала окон переобучения: start, start + C, … строго раньше end."""
    return pd.date_range(pd.Timestamp(start, tz="UTC"), end, freq=f"{int(cadence)}D", inclusive="left")


def window_of(t_ns: int, start: str, cadence: int) -> int:
    """Начало окна (нс UTC), которому принадлежит момент t (t ≥ start)."""
    s0 = pd.Timestamp(start, tz="UTC").value
    k = (int(t_ns) - s0) // (int(cadence) * DAY_NS)
    return s0 + int(k) * int(cadence) * DAY_NS


def train_rows(T: np.ndarray, Y: np.ndarray, fin: np.ndarray, M: np.ndarray, U: np.ndarray, s_ns: int, train_days: int,
               purge_ns: int, wmult: float, sub: float) -> tuple:
    """Маска строк обучения окна s и их веса (для одной пары или склейки пар — порядок строк сохраняется)."""
    tr = (T >= s_ns - int(train_days) * DAY_NS) & (T < s_ns - int(purge_ns)) & np.isfinite(Y) & fin
    tr &= M | (U < float(sub))
    w = np.where(M[tr], np.float32(wmult), np.float32(1.0 / float(sub))).astype(np.float32)
    return tr, w


def fit_window(blocks: Sequence[Dict[str, np.ndarray]], s_ns: int, head: str, train_days: int, tf_hours: int, wmult: float,
               sub: float, seed: int, threads: int = 1):
    """Модель окна s по блокам пар (по возрастанию имени): блок = {T, X (float32), Y, fin, M, U}. None — строк < MIN_TRAIN_ROWS."""
    from xgboost import XGBRegressor
    purge_ns = purge_bars(head) * int(tf_hours) * 3600 * 10 ** 9
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    ws: List[np.ndarray] = []
    for b in blocks:
        tr, w = train_rows(b["T"], b["Y"], b["fin"], b["M"], b["U"], s_ns, train_days, purge_ns, wmult, sub)
        if tr.any():
            xs.append(b["X"][tr])
            ys.append(b["Y"][tr])
            ws.append(w)
    n = int(sum(len(y) for y in ys))
    if n < MIN_TRAIN_ROWS:
        return None, n
    params = dict(TRAIN_PARAMS)
    params["n_jobs"] = int(threads)
    params["random_state"] = int(seed)
    mdl = XGBRegressor(**params)
    mdl.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    return mdl, n


def predict_rows(mdl, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Предсказания модели на строках rows (индексы) матрицы X; float32 → float64 (как дамп исследования)."""
    if mdl is None or not len(rows):
        return np.full(len(rows), np.nan)
    return mdl.predict(X[rows]).astype(np.float32).astype(np.float64)


def pair_order(pairs: Sequence[str]) -> List[str]:
    """Порядок пар в склейке обучения — по возрастанию имени (как PAIRS_ALL исследования)."""
    return sorted(pairs, key=pair_base)


def first_window_needed(t_needed: Optional[int], start: str, cadence: int) -> int:
    """Начало окна, с которого нужны предсказания (None — с самого start)."""
    if t_needed is None:
        return pd.Timestamp(start, tz="UTC").value
    return window_of(max(int(t_needed), pd.Timestamp(start, tz="UTC").value), start, cadence)
