"""
MR-Range, ступень M — порог и гейт ML (бриф `MR_Range_ML_2026-10.md` §2): ОДИН код для движка freqtrade
(`MRRangeFreqAI.populate_entry_trend`) и офлайн-стенда (`mr_stand.py`, ось `ml`) — паритет порога по построению.

Порог — скользящий перцентиль ПО СОБЫТИЯМ (порт `MACrossFreqAI_2h._event_quantile`): события = сигналы узла без ML после всех
фильтров правил с do_predict == 1 (`thr_mask_do_predict`), окно `window` событий, минимум `min_events`, квантиль q (доля
ОТСЕКАЕМЫХ событий), `shift(1)` — текущее событие в свой порог не входит; значение раскладывается на бары через ffill.
Гейт: вход, если балл головы СТРОГО выше порога (NaN-порог = нет входа — как `pred > pred_thr` у MACross).

Балл головы (выше = лучше, #48 — знак явно): mae_* / r_* / pa_* — само предсказание; ext_* — для лонга −предсказание
(«у предсказанного дна»), для шорта +предсказание.

Спецификация гейта (строка, как ось `ml` стенда): none | base_dp | veto:<голова>:<q> | seek:<голова>:<q> |
and_up:<г1>:<q1>:<г2>:<q2> | and_up3:<г1>:<q1>:<г2>:<q2>:<г3>:<q3>; голова `r` подставляется по носителю (r_<носитель>).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

WINDOW_DEFAULT: int = 30
MIN_EVENTS_DEFAULT: int = 10


def parse_spec(spec: str, carrier: Optional[str] = None) -> Tuple[str, List[Tuple[str, float]]]:
    """'and_up:r:0.3:mae_12:0.3' → ('and_up', [('r_k4_1444', 0.3), ('mae_12', 0.3)]). none / base_dp → (kind, [])."""
    parts = spec.split(":")
    kind = parts[0]
    if kind in ("none", "base_dp"):
        return kind, []
    if kind not in ("veto", "seek", "and_up", "and_up3"):
        raise ValueError(f"mr_gate: неизвестный гейт {spec}")
    rest = parts[1:]
    if len(rest) % 2:
        raise ValueError(f"mr_gate: голова без квантили в {spec}")
    heads = []
    for i in range(0, len(rest), 2):
        h = rest[i]
        if h in ("r", "ref_r", "nref_r", "rfix"):      # голова исхода / её правило — по носителю (rfix — v2, цель заморожена)
            if carrier is None:
                raise ValueError("mr_gate: голова r без носителя")
            h = f"{h}_{carrier}" if h != "r" else f"r_{carrier}"
        heads.append((h, float(rest[i + 1])))
    need = {"veto": 1, "seek": 1, "and_up": 2, "and_up3": 3}[kind]
    if len(heads) != need:
        raise ValueError(f"mr_gate: {kind} ждёт {need} голов: {spec}")
    return kind, heads


def head_score(head: str, pred: np.ndarray, side: np.ndarray, preds: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """Балл головы «выше = лучше»: ext — со знаком стороны (лонг −, шорт +); mae_H на шортах — голова короткой стороны maes_H,
    если она есть в предсказаниях (4h-трек, K3·6204 обе стороны); остальные — как есть."""
    pred = np.asarray(pred, dtype=float)
    if head.startswith("ext_"):
        return np.where(np.asarray(side) < 0, pred, -pred)
    if head.startswith("mae_") and preds is not None and ("maes_" + head[4:]) in preds:
        return np.where(np.asarray(side) < 0, np.asarray(preds["maes_" + head[4:]], dtype=float), pred)
    if head.startswith(("ref_ext_", "nref_ext_")):      # правило позиции в окне: для шорта направление зеркальное
        return np.where(np.asarray(side) < 0, -pred, pred)
    return pred


def event_threshold(score: np.ndarray, is_ev: np.ndarray, q: float, window: int = WINDOW_DEFAULT,
                    min_events: int = MIN_EVENTS_DEFAULT) -> np.ndarray:
    """Скользящий перцентиль балла по событиям (окно в событиях, shift(1)), разложенный на все бары (ffill)."""
    s = pd.Series(np.asarray(score, dtype=float))
    ev = s[np.asarray(is_ev, dtype=bool)]
    thr = ev.rolling(int(window), min_periods=int(min_events)).quantile(float(q)).shift(1)
    return thr.reindex(s.index).ffill().to_numpy(dtype=float)


def portfolio_threshold(ev_time: np.ndarray, ev_score: np.ndarray, q: float, window: int,
                        min_events: int = MIN_EVENTS_DEFAULT) -> Tuple[np.ndarray, np.ndarray]:
    """Порог ПО ПОРТФЕЛЮ (v2, бриф §9.2 / §9.4 A): перцентиль q баллов последних `window` событий ВСЕХ пар, строго раньше момента
    события (события разных пар на одном баре друг друга не видят), не меньше `min_events` событий; иначе NaN.

    ev_time — время события (int64, нс UTC), ev_score — балл головы (NaN — событие без балла в окно не входит).
    Возвращает (уникальные моменты событий по возрастанию, порог в каждый момент). Квантиль — линейная интерполяция (как
    `rolling.quantile` порога по паре)."""
    t = np.asarray(ev_time, dtype=np.int64)
    s = np.asarray(ev_score, dtype=float)
    ok = np.isfinite(s)
    order = np.argsort(t[ok], kind="stable")
    ts, ss = t[ok][order], s[ok][order]
    ut = np.unique(t)
    pos = np.searchsorted(ts, ut, side="left")                 # число событий строго раньше момента
    thr = np.full(len(ut), np.nan)
    w, me = int(window), int(min_events)
    for i, p in enumerate(pos):
        lo = max(0, p - w)
        if p - lo >= me:
            thr[i] = np.quantile(ss[lo:p], float(q))
    return ut, thr


def gate_mask(spec: str, preds: Dict[str, np.ndarray], ev_long: np.ndarray, ev_short: np.ndarray, do_predict: np.ndarray,
              carrier: Optional[str] = None, window: int = WINDOW_DEFAULT, min_events: int = MIN_EVENTS_DEFAULT,
              nan_pass: bool = False, thr_ext: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """Маска допуска сигналов (bool по барам) для гейта spec.

    preds — предсказания голов по барам (ключ = имя головы без '&-'); ev_long / ev_short — сигналы узла без ML (все фильтры правил,
    без окна торговли); do_predict — 1 там, где FreqAI выдал предсказание. none — все бары True; base_dp — do_predict == 1;
    прочие — do_predict == 1 и баллы всех голов строго выше своих порогов.
    thr_ext (v2) — готовые пороги по барам для голов (порог по портфелю, `portfolio_threshold`); голова без ключа — порог по паре."""
    n = len(do_predict)
    dp = np.asarray(do_predict, dtype=float) == 1.0
    kind, heads = parse_spec(spec, carrier)
    if kind == "none":
        return np.ones(n, dtype=bool)
    if kind == "base_dp":
        return dp
    ev_l = np.asarray(ev_long, dtype=bool)
    ev_s = np.asarray(ev_short, dtype=bool)
    side = np.where(ev_s & ~ev_l, -1, 1)
    is_ev = (ev_l | ev_s) & dp
    ok = dp.copy()
    for h, q in heads:
        if h not in preds:
            raise KeyError(f"mr_gate: нет предсказаний головы {h}")
        sc = head_score(h, preds[h], side, preds)
        if thr_ext is not None and h in thr_ext:
            thr = np.asarray(thr_ext[h], dtype=float)
        else:
            thr = event_threshold(sc, is_ev, q, window, min_events)
        with np.errstate(invalid="ignore"):
            # nan_pass (диагностика 01.10, вне пре-регистрации): пока у пары < min_events событий, сигнал пропускается без гейта
            ok &= (sc > thr) | (np.isnan(thr) if nan_pass else False)
    return ok
