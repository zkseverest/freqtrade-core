"""
Grid-Range, ступень M — порог и гейт ML (бриф `agent/factory/briefs/Grid_Range_ML_2026-10.md` §3): ОДИН код для офлайн-стенда
(`grid_stand.py`, ось `ml`) и будущего движка «по файлу предсказаний» (`GridRangePredFile`) — паритет порога по построению.
Порог по событиям и по портфелю — `analytics.signals.mr_gate` (event_threshold / portfolio_threshold) без изменений.

Отличия от `mr_gate` (носители Grid торгуют обе стороны):
  * балл головы «выше = лучше» со стороной сетапа: mae_H → на шортах голова maes_H, hold_H → holds_H, ref_hold → ref_holds
    (зеркальной головы нет, а шорт-событие есть → KeyError, а не тихая подмена); ext_O / ref_ext_O — знак стороны как в `mr_gate`;
    nref_* — обратный знак правила; rg_* / dg_* / прочие — как есть;
  * атомы гейта соединяются «+» (И): veto:<голова>:<q> | seek:<голова>:<q> (вход, если балл СТРОГО выше квантили q событий —
    q = доля отсекаемых) | abs:<голова>:<h> (вход, если балл > −h: предсказанная просадка / пробой дна мельче h ATR; rg — h = 0 →
    предсказанный исход > 0) | and_up:<г1>:<q1>:<г2>:<q2> и and_up3 (сокращения нескольких veto) | none | base_dp.
Гейт работает только на популяции do_predict == 1 (кроме none).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from analytics.signals import mr_gate as mg

WINDOW_DEFAULT: int = mg.WINDOW_DEFAULT
MIN_EVENTS_DEFAULT: int = mg.MIN_EVENTS_DEFAULT
event_threshold = mg.event_threshold
portfolio_threshold = mg.portfolio_threshold

# голова лонга → голова шорта (зеркальная метка, `grid_labels`)
_MIRROR: Tuple[Tuple[str, str], ...] = (("mae_", "maes_"), ("hold_", "holds_"))
_REF_MIRROR: Dict[str, str] = {"ref_hold": "ref_holds", "nref_hold": "nref_holds"}


def parse_spec(spec: str) -> List[Tuple[str, str, float]]:
    """'veto:mae_8:0.4+abs:hold_8:0.5' → [('veto', 'mae_8', 0.4), ('abs', 'hold_8', 0.5)]; none → []; base_dp → [('base_dp', '', 0)]."""
    out: List[Tuple[str, str, float]] = []
    for atom in spec.split("+"):
        parts = atom.split(":")
        kind = parts[0]
        if kind == "none":
            if spec != "none":
                raise ValueError(f"grid_gate: none в сочетании: {spec}")
            return []
        if kind == "base_dp":
            out.append(("base_dp", "", 0.0))
            continue
        rest = parts[1:]
        if kind in ("and_up", "and_up3"):
            need = 2 if kind == "and_up" else 3
            if len(rest) != 2 * need:
                raise ValueError(f"grid_gate: {kind} ждёт {need} голов: {atom}")
            out.extend(("veto", rest[i], float(rest[i + 1])) for i in range(0, len(rest), 2))
            continue
        if kind not in ("veto", "seek", "abs") or len(rest) != 2:
            raise ValueError(f"grid_gate: неизвестный атом {atom}")
        out.append((kind, rest[0], float(rest[1])))
    return out


def quantile_heads(spec: str) -> List[Tuple[str, float]]:
    """Головы и квантили атомов с порогом по событиям (veto / seek) — для файла событий порога по портфелю."""
    return [(h, v) for k, h, v in parse_spec(spec) if k in ("veto", "seek")]


def _mirror_name(head: str) -> Optional[str]:
    if head in _REF_MIRROR:
        return _REF_MIRROR[head]
    for lo, sh in _MIRROR:
        if head.startswith(lo):
            return sh + head[len(lo):]
    return None


def head_score(head: str, preds: Dict[str, np.ndarray], side: np.ndarray) -> np.ndarray:
    """Балл головы «выше = лучше» по барам (side — сторона события: +1 лонг / −1 шорт; на прочих барах +1)."""
    side = np.asarray(side)
    if head not in preds:
        raise KeyError(f"grid_gate: нет предсказаний / правила {head}")
    pred = np.asarray(preds[head], dtype=float)
    if head.startswith("ext_"):
        return np.where(side < 0, pred, -pred)
    if head.startswith(("ref_ext_", "nref_ext_", "ref_rg_", "nref_rg_", "ref_dg_", "nref_dg_")):
        # позиция в окне и глубина сетапа (SMA20 − close) / ATR — направленные величины: для шорта знак зеркальный
        return np.where(side < 0, -pred, pred)
    mir = _mirror_name(head)
    if mir is not None:
        if (side < 0).any():
            if mir not in preds:
                raise KeyError(f"grid_gate: шорт-события без зеркальной головы {mir} (для {head})")
            return np.where(side < 0, np.asarray(preds[mir], dtype=float), pred)
        return pred
    return pred


def gate_mask(spec: str, preds: Dict[str, np.ndarray], ev_long: np.ndarray, ev_short: np.ndarray, do_predict: np.ndarray,
              window: int = WINDOW_DEFAULT, min_events: int = MIN_EVENTS_DEFAULT,
              thr_ext: Optional[Dict[Tuple[str, float], np.ndarray]] = None) -> np.ndarray:
    """Маска допуска сигналов (bool по барам).

    ev_long / ev_short — события порога (сигналы узла без ML по всей истории кадра, со стороной и взаимным гашением);
    thr_ext — готовые пороги по барам для атомов (голова, q) (порог по портфелю); атом без ключа — порог по паре (окно window)."""
    n = len(do_predict)
    atoms = parse_spec(spec)
    if not atoms:
        return np.ones(n, dtype=bool)
    dp = np.asarray(do_predict, dtype=float) == 1.0
    ev_l = np.asarray(ev_long, dtype=bool)
    ev_s = np.asarray(ev_short, dtype=bool)
    side = np.where(ev_s & ~ev_l, -1, 1)
    is_ev = (ev_l | ev_s) & dp
    ok = dp.copy()
    for kind, h, v in atoms:
        if kind == "base_dp":
            continue
        sc = head_score(h, preds, side)
        with np.errstate(invalid="ignore"):
            if kind == "abs":
                ok &= sc > -v
            else:
                thr = thr_ext.get((h, v)) if thr_ext is not None else None
                if thr is None:
                    thr = event_threshold(sc, is_ev, v, window, min_events)
                ok &= sc > np.asarray(thr, dtype=float)
    return ok
