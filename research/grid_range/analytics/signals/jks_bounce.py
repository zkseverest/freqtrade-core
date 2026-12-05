"""Сетап JKS Bounce: касание / ложный прокол живого уровня ЖКС с возвратом → малый ход от уровня.

Единая точка истины ветки (журнал `JKS_Bounce_Research.md` §1.1, пре-регистрация 23.09.2026) для
событийного анализа (`runs/jks_bounce_events.py`), Target/Feature Lab (`compute` → маска) и будущей
стратегии `JKSBounce_15m`. Уровни — модуль `strategies_jks/jks_levels.py` через
`jks_any.jks_levels_frame` (та же конфигурация, что у движка `JKSLevels_15m`): лестница живых уровней
`lvl_up_1` / `lvl_dn_1` плюс ТФ и возраст ступени 1 (`lvl_up_tf_1`, `lvl_up_age_h_1`, …).

Единица — ATR14 базового ТФ (Уайлдер), зафиксированный на баре начала события.
Глубина захода за уровень (экстремум за событие): T0 < 0 (касания нет, подход ближе 0.5 ATR),
T1 ≤ 0.25, T2 ≤ 0.5, T3 ≤ 1.0, T4 > 1.0 ATR. Возврат (первое закрытие обратно): C0 — закрытий за
уровнем не было, C1 — следующим баром, C4 — в пределах 4 баров (прокол на 1h), C16 — 16 баров (прокол
на 4h), Cinf — не вернулись за 16 баров (пробой состоялся, контроль). Сигнальный бар: T0 — свеча
разворота в зоне; T1–T4 — бар возврата. Вход — открытие бара ПОСЛЕ сигнального.

Каузальность: `lvl_*` на баре i отражают состояние на ЗАКРЫТИИ бара i (пробой на баре i убивает
уровень), поэтому кандидат уровня берётся с бара i−1; ATR/EMA — по закрытым барам.
Все пороги заморожены пре-регистрацией (§3 журнала): выбор по результату запрещён.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .jks_any import RULE_MIN, jks_levels_frame
except ImportError:                      # запуск как отдельный файл (sys.path на analytics/signals)
    from jks_any import RULE_MIN, jks_levels_frame  # type: ignore

# ── пре-зарегистрированные константы (§1.1–§3) ──
ATR_LEN = 14                  # ATR базового ТФ
ZONE_ATR = 0.5                # начало события: ближе 0.5 ATR к уровню
DEPTH_EDGES = (0.25, 0.5, 1.0)  # границы T1 / T2 / T3; выше — T4
RETURN_EDGES = (1, 4, 16)     # границы C1 / C4 / C16 (баров от первого закрытия за уровнем)
MAX_BEYOND_BARS = 16          # дольше — Cinf (пробой состоялся)
AWAY_ATR = 1.0                # новое событие на том же уровне — после ухода цены на 1 ATR
APPROACH_ATR = 2.0            # скорость подхода: баров от дистанции 2 ATR до начала события
IMPULSE_BARS = 8              # ≤ 8 баров — импульс, иначе дрейф
APPROACH_LOOKBACK = 96
EMA_LEN = 200                 # положение цены относительно EMA200 базового ТФ
MIN_LEVEL_TF_MIN = 60         # главная ячейка: ТФ уровня ≥ 1h
MAIN_DEPTH = ("T1", "T2", "T3")
MAIN_RETURN = ("C0", "C1", "C4")
# гипотетическая сделка
STOP_PAD_ATR = 0.25           # стоп = экстремум захода + 0.25 ATR
TAKE_ATR = 1.0                # тейк = min(1 ATR, ½ пути до следующего живого уровня)
TIME_EXIT_BARS = 16
HORIZONS = (4, 8, 16, 32)
HIT_BARS = 32                 # «+1 ATR раньше −1 ATR» — в пределах 32 баров
COST_RT = 0.0004 * 2 + 0.0002  # тейкер × 2 + проскальзывание, доля от номинала
NOTIONAL = 1000.0

TF_MINUTES: Dict[str, int] = {**RULE_MIN, "": 0}
TF_LABEL: Dict[str, str] = {"30min": "30m", "1h": "1h", "2h": "2h", "4h": "4h", "1D": "1D", "W-MON": "1W", "MS": "1M", "": "—"}
# Попытка №2 (пре-регистрация 23.09.2026, указание пользователя): горизонт наблюдения до 24 часов и
# расширенная лестница с недельными (понедельник 00:00 UTC) и месячными уровнями; жизнь ступени ≈ 360 её
# баров, как у остальных (30m→7д … 1D→365д): 1W → 2520 д, 1M → 10950 д — фактически «до пробоя».
LADDER_EXT: Dict[str, int] = {"30min": 7, "1h": 14, "2h": 30, "4h": 60, "1D": 365, "W-MON": 2520, "MS": 10950}
HORIZONS_LONG = (4, 8, 16, 32, 64, 96)
TIME_EXIT_BARS_LONG = 96      # тайм-выход 24 часа (та же конструкция стопа и тейка)
HIT_BARS_LONG = 96


def levels_frame(df: pd.DataFrame, ladder: Optional[Dict[str, int]] = None) -> pd.DataFrame:
    """Уровни модулем движка с заданной лестницей (None — лестница движка; LADDER_EXT — попытка №2)."""
    return jks_levels_frame(df, ladder=ladder)


def atr_wilder(df: pd.DataFrame, n: int = ATR_LEN) -> pd.Series:
    """ATR Уайлдера по закрытым барам (ewm alpha = 1/n)."""
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def depth_class(pen_atr: float) -> str:
    """Класс глубины по заходу за уровень в ATR (< 0 — касания не было)."""
    if pen_atr < 0:
        return "T0"
    for k, edge in enumerate(DEPTH_EDGES):
        if pen_atr <= edge:
            return f"T{k + 1}"
    return "T4"


def return_class(k: Optional[int]) -> str:
    """Класс возврата по числу баров от первого закрытия за уровнем (None — закрытий не было)."""
    if k is None:
        return "C0"
    for edge in RETURN_EDGES:
        if k <= edge:
            return f"C{edge}"
    return "Cinf"


def _scan_side(sign: int, lvl: np.ndarray, tf: np.ndarray, age: np.ndarray,
               o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
               atr: np.ndarray, ema: np.ndarray) -> List[dict]:
    """
    Одна сторона: sign=+1 — сопротивление (уровень выше, отскок = шорт), −1 — поддержка (лонг).
    Заход за уровень pen = sign × (экстремум − L) > 0; закрытие за уровнем — sign × (close − L) > 0.
    """
    n = len(c)
    ext = h if sign > 0 else l
    events: List[dict] = []
    active: Optional[dict] = None
    block: Dict[float, float] = {}     # уровень → ATR события: ждать ухода на AWAY_ATR
    touches: Dict[float, int] = {}     # уровень → сколько касаний (T1–T4) уже было
    for i in range(1, n):
        if active is None:
            L, a = lvl[i - 1], atr[i]
            if not (np.isfinite(L) and np.isfinite(a)) or a <= 0:
                continue
            key = round(float(L), 10)
            if key in block:
                if abs(c[i] - L) >= block[key]:
                    del block[key]
                else:
                    continue
            pen = sign * (ext[i] - L)
            if pen < -ZONE_ATR * a:
                continue
            bars = None
            for j in range(i - 1, max(-1, i - APPROACH_LOOKBACK - 1), -1):
                if abs(c[j] - L) >= APPROACH_ATR * a:
                    bars = i - j
                    break
            active = {"L": float(L), "key": key, "tf": str(tf[i - 1]), "age_h": float(age[i - 1]),
                      "start": i, "atr": float(a), "max_pen": pen, "first_beyond": None,
                      "t0_done": False, "prior_touches": touches.get(key, 0), "approach_bars": bars}
        else:
            pen = sign * (ext[i] - active["L"])
            active["max_pen"] = max(active["max_pen"], pen)
        ev = active
        L, a = ev["L"], ev["atr"]
        touched = ev["max_pen"] >= 0.0
        beyond = sign * (c[i] - L) > 0.0

        def _row(sig_i: int, k: Optional[int], cls_c: str) -> dict:
            return {"side": "up" if sign > 0 else "dn", "sign": sign, "L": L, "tf": ev["tf"],
                    "age_h": ev["age_h"], "start_i": ev["start"], "signal_i": sig_i, "atr": a,
                    "depth_atr": ev["max_pen"] / a, "T": depth_class(ev["max_pen"] / a), "C": cls_c,
                    "k_return": -1 if k is None else k, "first_beyond_i": -1 if ev["first_beyond"] is None else ev["first_beyond"],
                    "prior_touches": ev["prior_touches"],
                    "approach_bars": -1 if ev["approach_bars"] is None else ev["approach_bars"],
                    "impulse": ev["approach_bars"] is not None and ev["approach_bars"] <= IMPULSE_BARS,
                    "above_ema": bool(c[sig_i] > ema[sig_i]) if np.isfinite(ema[sig_i]) else False,
                    "ext_price": L + sign * ev["max_pen"]}

        if not touched:
            # T0: свеча разворота в зоне (закрытие дальше от уровня, чем открытие), касания ещё не было
            if not ev["t0_done"] and pen >= -ZONE_ATR * a and sign * (c[i] - o[i]) < 0.0:
                events.append(_row(i, None, "C0"))
                ev["t0_done"] = True
            if sign * (c[i] - L) <= -AWAY_ATR * a:      # ушли на 1 ATR без касания — событие закрыто
                active = None
            continue
        if beyond:
            if ev["first_beyond"] is None:
                ev["first_beyond"] = i
            elif i - ev["first_beyond"] >= MAX_BEYOND_BARS:   # пробой состоялся — контроль
                events.append(_row(i, i - ev["first_beyond"], "Cinf"))
                block[ev["key"]] = a
                touches[ev["key"]] = touches.get(ev["key"], 0) + 1
                active = None
            continue
        # закрылись на исходной стороне после касания — сигнал возврата
        k = None if ev["first_beyond"] is None else i - ev["first_beyond"]
        events.append(_row(i, k, return_class(k)))
        block[ev["key"]] = a
        touches[ev["key"]] = touches.get(ev["key"], 0) + 1
        active = None
    return events


def detect_events(lv: pd.DataFrame) -> pd.DataFrame:
    """
    События обеих сторон по фрейму с уровнями (колонки `open high low close`, `lvl_up_1`, `lvl_dn_1`,
    `lvl_up_tf_1`, `lvl_dn_tf_1`, `lvl_up_age_h_1`, `lvl_dn_age_h_1`). Возвращает таблицу событий
    (индексы баров — позиции в `lv`), отсортированную по сигнальному бару.
    """
    if lv.empty:
        return pd.DataFrame()
    o, h, l, c = (lv[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close"))
    atr = atr_wilder(lv).to_numpy(dtype="float64")
    ema = lv["close"].ewm(span=EMA_LEN, adjust=False, min_periods=EMA_LEN).mean().to_numpy(dtype="float64")
    rows = _scan_side(+1, lv["lvl_up_1"].to_numpy(dtype="float64"), lv["lvl_up_tf_1"].astype(str).to_numpy(),
                      lv["lvl_up_age_h_1"].to_numpy(dtype="float64"), o, h, l, c, atr, ema)
    rows += _scan_side(-1, lv["lvl_dn_1"].to_numpy(dtype="float64"), lv["lvl_dn_tf_1"].astype(str).to_numpy(),
                       lv["lvl_dn_age_h_1"].to_numpy(dtype="float64"), o, h, l, c, atr, ema)
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    ev["tf_min"] = ev["tf"].map(TF_MINUTES).fillna(0).astype(int)
    ev["main_cell"] = ev["T"].isin(MAIN_DEPTH) & ev["C"].isin(MAIN_RETURN) & (ev["tf_min"] >= MIN_LEVEL_TF_MIN)
    return ev.sort_values(["signal_i", "side"]).reset_index(drop=True)


def simulate_trade(direction: int, entry: float, stop: float, take: float,
                   h: np.ndarray, l: np.ndarray, c: np.ndarray, start: int,
                   max_bars: int = TIME_EXIT_BARS) -> tuple:
    """
    Гипотетическая сделка от открытия бара `start`: стоп проверяется раньше тейка (оба на одном
    баре → стоп, консервативно), тайм-выход по закрытию последнего бара. Возвращает
    (цена выхода, причина, индекс бара выхода).
    """
    n = len(c)
    last = min(n - 1, start + max_bars - 1)
    for j in range(start, last + 1):
        if direction > 0:
            if l[j] <= stop:
                return stop, "stop", j
            if h[j] >= take:
                return take, "take", j
        else:
            if h[j] >= stop:
                return stop, "stop", j
            if l[j] <= take:
                return take, "take", j
    return c[last], "time", last


# ── режим `structure` (серия 3 фабрики JKS_H: гипотезы H2 + H3, журнал §7.2) ──
CONFIRM_BARS = (2, 4)         # m: столько баров без нового экстремума подтверждают пивот E
MAX_BEYOND_STRUCT = 96        # дольше за уровнем без подтверждённого экстремума — событие не берётся
MAX_RETURN_BARS = 32          # K: максимум баров от E до закрытия обратно на исходную сторону
MAX_RETEST_BARS = 32          # тайминг (c): лимит по цене L живёт столько баров после возврата


def _scan_structure_side(sign: int, lvl: np.ndarray, tf: np.ndarray,
                         o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                         atr: np.ndarray, ema: np.ndarray,
                         confirm_bars: Tuple[int, ...]) -> List[dict]:
    """
    Ложный пробой одной стороны: sign = +1 — пробой сопротивления вверх (сделка после возврата — шорт),
    sign = −1 — пробой поддержки вниз (сделка — лонг).

    Один заход за уровень = один интервал от первого ЗАКРЫТИЯ за уровнем L. Внутри него для каждого m
    ищется экстремум E, подтверждённый m барами без обновления (подтверждение на баре E + m), затем —
    первое закрытие обратно на исходной стороне, начиная с бара подтверждения и не позже K баров после E.
    Всё каузально: E и его подтверждение известны на баре conf, возврат — на баре ret, вход — позже.
    """
    n = len(c)
    ext_arr = h if sign > 0 else l          # экстремум ЗА уровнем
    rows: List[dict] = []
    i = 1
    while i < n:
        L, a = lvl[i - 1], atr[i]
        if not (np.isfinite(L) and np.isfinite(a)) or a <= 0 or sign * (c[i] - L) <= 0:
            i += 1
            continue
        start = i                            # первое закрытие за уровнем
        end = min(n - 1, start + MAX_BEYOND_STRUCT)
        best_j, best_v = start, ext_arr[start]
        conf: Dict[int, Tuple[int, int, float]] = {}
        j = start
        while j <= end:
            if sign * (ext_arr[j] - best_v) > 0:
                best_j, best_v = j, ext_arr[j]
            for m in confirm_bars:
                if m not in conf and j - best_j >= m:
                    conf[m] = (j, best_j, float(best_v))    # (бар подтверждения, бар E, цена E)
            if len(conf) == len(confirm_bars):
                break
            j += 1
        # следующий заход ищем после того, как цена закрылась обратно на исходной стороне
        # (иначе — после окна наблюдения): один заход за уровень = один набор событий, по одному на m
        back = -1
        for k in range(start + 1, end + 1):
            if sign * (c[k] - L) <= 0:
                back = k
                break
        nxt = (back + 1) if back >= 0 else (end + 1)
        for m, (cf, ej, ev) in conf.items():
            # возврат: первое закрытие на исходной стороне, начиная с бара подтверждения,
            # не позже K баров после E (дальше — событие без возврата, пригодно только для тайминга b)
            ret = -1
            last = min(n - 1, ej + MAX_RETURN_BARS)
            for k in range(cf, last + 1):
                if sign * (c[k] - L) <= 0:
                    ret = k
                    break
            retest = -1
            if ret >= 0:
                # тайминг (c): касание уровня L с исходной стороны после возврата
                for k in range(ret + 1, min(n - 1, ret + MAX_RETEST_BARS) + 1):
                    if (sign > 0 and h[k] >= L) or (sign < 0 and l[k] <= L):
                        retest = k
                        break
            rows.append({"side": "up" if sign > 0 else "dn", "sign": sign, "L": float(L),
                         "tf": str(tf[start - 1]), "atr": float(a), "m": m,
                         "start_i": start, "e_i": ej, "e_price": ev, "conf_i": cf,
                         "depth_atr": sign * (ev - L) / a, "ret_i": ret,
                         "ret_bars_after_e": -1 if ret < 0 else ret - ej,
                         "retest_i": retest,
                         "above_ema": bool(c[cf] > ema[cf]) if np.isfinite(ema[cf]) else False})
        i = nxt
    return rows


def detect_structure(lv: pd.DataFrame, confirm_bars: Tuple[int, ...] = CONFIRM_BARS) -> pd.DataFrame:
    """
    События режима `structure` (H2): уровень пробит закрытием, за ним подтверждённый пивотом экстремум E,
    затем возврат на исходную сторону. Колонки — атрибуты события; тайминг входа (H3: a / b / c),
    стоп (E ± pad) и тейк задаются потребителем (скрипт серии 3), потому что они — оси свипа.
    """
    if lv.empty:
        return pd.DataFrame()
    o, h, l, c = (lv[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close"))
    atr = atr_wilder(lv).to_numpy(dtype="float64")
    ema = lv["close"].ewm(span=EMA_LEN, adjust=False, min_periods=EMA_LEN).mean().to_numpy(dtype="float64")
    rows = _scan_structure_side(+1, lv["lvl_up_1"].to_numpy(dtype="float64"), lv["lvl_up_tf_1"].astype(str).to_numpy(),
                                o, h, l, c, atr, ema, confirm_bars)
    rows += _scan_structure_side(-1, lv["lvl_dn_1"].to_numpy(dtype="float64"), lv["lvl_dn_tf_1"].astype(str).to_numpy(),
                                 o, h, l, c, atr, ema, confirm_bars)
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    ev["tf_min"] = ev["tf"].map(TF_MINUTES).fillna(0).astype(int)
    return ev.sort_values(["conf_i", "side", "m"]).reset_index(drop=True)


def compute(df: pd.DataFrame) -> pd.Series:
    """True на сигнальных барах главной ячейки (T1–T3 × C0/C1/C4, уровень ТФ ≥ 1h), лонг или шорт."""
    lv = jks_levels_frame(df)
    ev = detect_events(lv)
    mask = np.zeros(len(df), dtype=bool)
    if not ev.empty:
        mask[ev.loc[ev["main_cell"], "signal_i"].to_numpy()] = True
    return pd.Series(mask, index=df.index)
