"""
Блок признаков «состояние сделки» (`ma_trade_state`) и ядро гипотетической сделки сегмента — ОДИН файл
для лаборатории (Target Lab / Feature Lab / маски `analytics/signals/ma_cross_in_trade*.py`) и движка
`MACrossFreqAI_2h` (ветка MLExit, бриф `MACross2h_ZEC_ML_exit_2026-09.md` §4, 25.09.2026).

Сегмент состояния — бары от последнего креста c (включительно) до следующего креста. Гипотетическая сделка
сегмента = сделка движка по этому кресту: вход по open[c+1], ATR сигнального бара c, стоп sl_mult·ATR,
тейк tp_mult·ATR (оба от цены входа), тайм-барьер max_bars (сделка занимает бары c+1 … c+max_bars, выход по
времени на открытии c+max_bars+1). Решение выхода принимается по ЗАКРЫТОМУ бару t и исполняется по open[t+1],
поэтому бары решения — c+1 … c+max_bars−1.

Почему якорь — последний крест, а не фактическая сделка: признаки FreqAI считаются по датафрейму для всех
баров (обучение), фактических сделок датафрейм не знает. Реальная сделка входит только на кресте, поэтому
при сделке из текущего сегмента признаки совпадают с её состоянием точно; если состояние EMA развернулось
против открытой позиции (новый сегмент), признаки описывают новый сегмент — движок трактует это как утрату
тренда (правило выхода, `exit_ml`).

Метка сегмента-направления d = знак креста c = знак EMA_short − EMA_long на барах сегмента.
Lookahead: только текущий и прошлые бары; на баре креста c цена входа ещё неизвестна (open[c+1] — будущее),
поэтому на нём ход/пик/откат = 0.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

try:
    # движок уже положил свой каталог в sys.path; лаборатория — `analytics` (там свой пакет `signals`
    # с теми же формулами atr/cross_dir/state_sign). Путь НЕ трогаем, если ядро уже доступно: иначе в процессе
    # лаборатории `signals` подменился бы копией движка (без MA_CROSS_PRIMARY → ошибка #43)
    from signals._ma_cross_core import (atr as _atr, cross_dir as _cross_dir, moving_average as _ma,
                                        primary_params as _primary, state_sign as _state_sign)
except ImportError:  # автономный импорт файла
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from signals._ma_cross_core import (atr as _atr, cross_dir as _cross_dir, moving_average as _ma,  # noqa: E402
                                        primary_params as _primary, state_sign as _state_sign)

GROUP = "ma_trade_state"

# Параметры конструкции по умолчанию = каркас ZEC 2h (стоп 3 / тейк 6 ATR, тайм-барьер 72)
SL_MULT, TP_MULT, MAX_BARS = 3.0, 6.0, 72


def segment_state(df: pd.DataFrame, cross: Optional[tuple[int, int, str]] = None, sl_mult: float = SL_MULT,
                  tp_mult: float = TP_MULT, max_bars: int = MAX_BARS) -> dict[str, np.ndarray]:
    """
    Состояние гипотетической сделки последнего креста на КАЖДОМ баре (по закрытию бара t).

    Возвращает массивы длины len(df):
      d        — направление сегмента (+1/−1; 0 до первого креста)
      c        — индекс бара креста сегмента (−1 до первого креста)
      age      — t − c (баров с креста; на баре креста 0)
      entry    — цена входа open[c+1] (NaN на баре креста и до первого креста)
      atr_sig  — ATR14 бара креста (делитель барьеров)
      mfe      — лучший ход в сторону d с входа по high/low баров c+1…t, в ATR креста (≥ 0)
      mae      — худший ход против d с входа, в ATR креста (≥ 0)
      move     — d·(close[t] − entry) / ATR креста
      peak_age — t − (бар пика mfe)
      path     — Σ|Δclose| с входа (длина пути в ценах; для эффективности хода)
      sl_hit   — стоп задет на барах c+1…t
      tp_hit   — тейк задет на барах c+1…t
      alive_notp — сделка без тейка жива на закрытии t и бар t — бар решения (c+1 ≤ t ≤ c+max_bars−1, стопа не было)
      alive_tp   — то же для базовой конструкции с тейком (стопа и тейка не было)
    """
    sp, lp, kind = cross if cross else _primary()
    n = len(df)
    op = df["open"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    cd = _cross_dir(df, sp, lp, kind).to_numpy(float)

    out = {k: np.full(n, np.nan) for k in ("entry", "atr_sig", "mfe", "mae", "move", "peak_age", "path")}
    out["d"] = np.zeros(n)
    out["c"] = np.full(n, -1, dtype=np.int64)
    out["age"] = np.full(n, np.nan)
    for k in ("sl_hit", "tp_hit", "alive_notp", "alive_tp"):
        out[k] = np.zeros(n, dtype=bool)

    c, d, e, A = -1, 0.0, np.nan, np.nan
    best, worst, pk, pth, slh, tph = 0.0, 0.0, -1, 0.0, False, False
    for t in range(n):
        if cd[t] != 0.0:
            c, d, e, A = t, float(cd[t]), np.nan, float(a[t])
            best, worst, pk, pth, slh, tph = 0.0, 0.0, t, 0.0, False, False
        if c < 0:
            continue
        if t == c + 1:
            e = op[t]
        if t >= c + 1 and np.isfinite(e):
            fav = d * ((hi[t] if d > 0 else lo[t]) - e)
            adv = d * (e - (lo[t] if d > 0 else hi[t]))
            if fav > best:
                best, pk = fav, t
            worst = max(worst, adv)
            if np.isfinite(A) and A > 0:
                if d > 0:
                    slh = slh or bool(lo[t] <= e - sl_mult * A)
                    tph = tph or bool(hi[t] >= e + tp_mult * A)
                else:
                    slh = slh or bool(hi[t] >= e + sl_mult * A)
                    tph = tph or bool(lo[t] <= e - tp_mult * A)
            pth += abs(cl[t] - (cl[t - 1] if t > c + 1 else e))
        out["d"][t] = d
        out["c"][t] = c
        out["age"][t] = t - c
        out["atr_sig"][t] = A
        out["sl_hit"][t] = slh
        out["tp_hit"][t] = tph
        if t >= c + 1 and np.isfinite(e) and np.isfinite(A) and A > 0:
            out["entry"][t] = e
            out["mfe"][t] = best / A
            out["mae"][t] = worst / A
            out["move"][t] = d * (cl[t] - e) / A
            out["peak_age"][t] = t - pk
            out["path"][t] = pth
            decision = t <= c + max_bars - 1
            out["alive_notp"][t] = decision and not slh
            out["alive_tp"][t] = decision and not slh and not tph
        elif t == c:
            out["mfe"][t] = 0.0
            out["mae"][t] = 0.0
            out["move"][t] = 0.0
            out["peak_age"][t] = 0.0
            out["path"][t] = 0.0
    return out


def build(df: pd.DataFrame, cross: Optional[tuple[int, int, str]] = None, sl_mult: float = SL_MULT,
          tp_mult: float = TP_MULT, max_bars: int = MAX_BARS) -> pd.DataFrame:
    """
    Признаки состояния сделки сегмента (все в сторону d, безразмерные, с клипом):
      ts_age_frac        — возраст с креста / max_bars (клип 1.5)
      ts_move_atr        — текущий ход с цены входа, ATR креста
      ts_mfe_atr         — лучший ход с входа (пик), ATR креста
      ts_mae_atr         — худший ход против с входа, ATR креста
      ts_pull_atr        — откат от пика до close, ATR креста
      ts_pull_frac       — откат / max(пик, 0.5 ATR) — доля отданного хода
      ts_peak_age_frac   — баров с пика / max_bars
      ts_to_tp_atrnow    — расстояние от close до уровня тейка, в ТЕКУЩЕМ ATR (≤ 0 — за тейком)
      ts_to_sl_atrnow    — расстояние от close до уровня стопа, в текущем ATR
      ts_atr_ratio       — ATR[t] / ATR креста (расширение волатильности с креста)
      ts_eff             — эффективность хода с входа: ход / путь (Kaufman)
      ts_tp_hit          — тейк-уровень уже задет (0/1)
      ts_sl_hit          — стоп-уровень уже задет (0/1)
      ts_dir             — направление сегмента (+1/−1)
    На баре креста ход/пик/откат/путь = 0, расстояния — от close креста. До первого креста — NaN.
    """
    st = segment_state(df, cross, sl_mult, tp_mult, max_bars)
    cl = df["close"].to_numpy(float)
    a_now = _atr(df).to_numpy(float)
    d, A, e = st["d"], st["atr_sig"], st["entry"]
    base = np.where(np.isfinite(e), e, cl)                     # на баре креста — от close креста
    tp_lvl = base + d * tp_mult * A
    sl_lvl = base - d * sl_mult * A
    with np.errstate(divide="ignore", invalid="ignore"):
        pull = st["mfe"] - st["move"]
        feats = {
            "ts_age_frac": np.clip(st["age"] / max_bars, 0.0, 1.5),
            "ts_move_atr": np.clip(st["move"], -10.0, 15.0),
            "ts_mfe_atr": np.clip(st["mfe"], 0.0, 15.0),
            "ts_mae_atr": np.clip(st["mae"], 0.0, 10.0),
            "ts_pull_atr": np.clip(pull, 0.0, 15.0),
            "ts_pull_frac": np.clip(pull / np.maximum(st["mfe"], 0.5), 0.0, 5.0),
            "ts_peak_age_frac": np.clip(st["peak_age"] / max_bars, 0.0, 1.5),
            "ts_to_tp_atrnow": np.clip(d * (tp_lvl - cl) / a_now, -15.0, 15.0),
            "ts_to_sl_atrnow": np.clip(d * (cl - sl_lvl) / a_now, -10.0, 20.0),
            "ts_atr_ratio": np.clip(a_now / A, 0.0, 5.0),
            "ts_eff": np.clip(np.where(st["path"] > 0, d * (cl - base) / st["path"], 0.0), -1.0, 1.0),
            "ts_tp_hit": st["tp_hit"].astype(float),
            "ts_sl_hit": st["sl_hit"].astype(float),
            "ts_dir": d.astype(float),
        }
    out = pd.DataFrame(feats, index=df.index)
    out.loc[st["c"] < 0, :] = np.nan                            # до первого креста состояния нет
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Метки голов выхода (перенесены сюда 25.09.2026 из `target_lab/targets/ma_state_continuation.py` без изменений
# формул, чтобы лаборатория и движок считали ОДИН код; модуль лаборатории вызывает эти функции)
# ─────────────────────────────────────────────────────────────────────────────
def hold_label(df: pd.DataFrame, cross: tuple[int, int, str], mode: str = "barrier", horizon: int = 1,
               k: float = 2.0) -> np.ndarray:
    """
    Метка T-hold на каждом баре t по направлению состояния d = sign(EMA_short − EMA_long), в ATR14 бара t:
      mode="mfe_net" — d·(худшая цена после лучшей − close[t]) / ATR[t] на барах t+1…t+H (бар пика в откат не входит;
                       нет хода в пользу → −MAE), клип [−10, 10];
      mode="barrier" — 1.0, если +k·ATR[t] в сторону d задет РАНЬШЕ −k·ATR[t] внутри H (оба в одном баре → против,
                       таймаут → 0.0), иначе 0.0.
    NaN — хвост без полного окна, неопределённое состояние или ATR.
    """
    n = len(df)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    H = int(horizon)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A, c0 = dd[t], a[t], cl[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        wh, wl = hi[t + 1: t + 1 + H], lo[t + 1: t + 1 + H]
        if mode == "mfe_net":
            fav = (wh - c0) if d > 0 else (c0 - wl)
            ki = int(np.argmax(fav))
            if fav[ki] > 0:
                rest_adv = wl[ki + 1:] if d > 0 else wh[ki + 1:]
            else:
                rest_adv = wl if d > 0 else wh
            end = cl[t + H]
            if d > 0:
                floor = min(float(rest_adv.min()) if len(rest_adv) else end, end)
            else:
                floor = max(float(rest_adv.max()) if len(rest_adv) else end, end)
            lab[t] = float(np.clip(d * (floor - c0) / A, -10.0, 10.0))
        else:  # barrier
            up, dn = c0 + d * k * A, c0 - d * k * A
            if d > 0:
                f_hit, a_hit = wh >= up, wl <= dn
            else:
                f_hit, a_hit = wl <= up, wh >= dn
            fi = int(np.argmax(f_hit)) if f_hit.any() else H + 1
            ai = int(np.argmax(a_hit)) if a_hit.any() else H + 1
            lab[t] = 1.0 if fi < ai else 0.0
    return lab


CUT_NOW_RR_CAP = 5.0          # MLExit v2 (фаза 7): потолок отношения «до тейка / до стопа» от текущей цены у `cut_now`


def mae_fwd_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    MLExit v2 (поправка брифа §10.2, фаза 7): метка `mae_fwd` — forward-MAE от close[t] за H баров по направлению
    состояния d = sign(EMA_short − EMA_long), в ATR14 бара t: MAE = d·(close[t] − худшая цена t+1…t+H) / ATR[t],
    клип [0, 10]. Метка = −MAE (больше — мельче откат против позиции), чтобы правило H2 «резать при предсказании
    ≤ порога» было тем же, что у `cut` (#48, знак головы): «предсказанный откат ≥ q-квантиля» = «−MAE ≤ (1 − q)-квантиля».
    Определена на всех барах с d ≠ 0; хвост без полного окна и неопределённое состояние — NaN.
    """
    n = len(df)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    H = int(horizon)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        worst = lo[t + 1: t + 1 + H].min() if d > 0 else hi[t + 1: t + 1 + H].max()
        lab[t] = -float(np.clip(d * (cl[t] - worst) / A, 0.0, 10.0))
    return lab


TOP_FAV_ATR, TOP_ADV_ATR = 0.5, 1.0   # MLExit v7 (бриф §15.2): `top_ahead` — нет нового хода > 0.5 ATR, откат ≥ 1.0 ATR


def ext_smoothed(df: pd.DataFrame, order: int) -> np.ndarray:
    """
    MLExit v7 (бриф §15.2): сглаженные экстремумы s[t] ∈ [−1, 1] по формулам `target_lab/targets/extrema_smoothed.py` —
    локальные максимумы high (+1) и минимумы low (−1) в окне ±order (`argrelextrema`, ≥ / ≤ — плато размечается целиком;
    бар, который и максимум, и минимум, = +1, как в модуле лаборатории), гаусс σ = max(1, order / 4).
    Отличие (деталь формулы в рамках брифа «нормировка к ±1, +1 у максимума»): делитель — пик ядра Гаусса на одиночном
    импульсе (каждый одиночный экстремум = ±1, наложения обрезаются клипом [−1, 1]), а не глобальный максимум ряда:
    глобальный делитель зависит от загруженного отрезка (FreqAI считает метки по окну, обрезанному на конце обучения, —
    масштаб метки менялся бы от окна к окну, а паритет лаборатория ↔ движок зависел бы от длины истории).
    Метка определена только там, где все нужные бары есть: экстремум в t' требует баров t'±order, значение в t — экстремумов
    t±radius (radius ядра Гаусса) → NaN у первых и последних order + radius баров. Значение не зависит от среза датафрейма.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import argrelextrema
    n, o = len(df), int(order)
    out = np.full(n, np.nan)
    sigma = max(1.0, o / 4.0)
    radius = int(4.0 * sigma + 0.5)                  # truncate = 4.0 (умолчание gaussian_filter1d)
    edge = o + radius
    if n <= 2 * edge:
        return out
    lows, highs = df["low"].to_numpy(float), df["high"].to_numpy(float)
    lab = np.zeros(n, dtype=float)
    mn = argrelextrema(lows, np.less_equal, order=o)[0]
    mx = argrelextrema(highs, np.greater_equal, order=o)[0]
    mn = mn[(mn >= o) & (mn <= n - 1 - o)]           # только экстремумы с полным окном ±order
    mx = mx[(mx >= o) & (mx <= n - 1 - o)]
    lab[mn] = -1.0
    lab[mx] = 1.0
    sm = gaussian_filter1d(lab, sigma=sigma, mode="constant", cval=0.0)
    imp = np.zeros(2 * radius + 1)
    imp[radius] = 1.0
    peak = float(gaussian_filter1d(imp, sigma=sigma, mode="constant", cval=0.0)[radius])
    s = np.clip(sm / peak, -1.0, 1.0)
    out[edge:n - edge] = s[edge:n - edge]
    return out


def ext_label(df: pd.DataFrame, cross: tuple[int, int, str], order: int) -> np.ndarray:
    """
    MLExit v7 (бриф §15.2): метка головы `cut` в режиме `ext` — `cont_ext` = −d·s[t], d = sign(EMA_short − EMA_long) на баре t
    (состояние каркаса), s — `ext_smoothed`. Высокое значение — «вершины по направлению состояния рядом нет», низкое — «вершина
    рядом». NaN — края без полной метки или неопределённое состояние (движок → 0.0).
    """
    d = _state_sign(df, *cross).to_numpy(float)
    s = ext_smoothed(df, order)
    lab = -d * s
    lab[d == 0.0] = np.nan
    return lab


def top_ahead_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int, fav_atr: float = TOP_FAV_ATR,
                    adv_atr: float = TOP_ADV_ATR) -> np.ndarray:
    """
    MLExit v7 (бриф §15.2): метка головы `cut` в режиме `top_ahead` — `cont_top` = 1 − top_ahead. Бар t — вершина по направлению
    состояния d = sign(EMA_short − EMA_long), если на барах t+1…t+m лучшая цена по d не выше high[t] + fav·ATR[t] (шорт: не ниже
    low[t] − fav·ATR[t]) И ход против d от close[t] ≥ adv·ATR[t] достигнут внутри t+1…t+m. Метка 1 — «продолжение / не вершина»,
    0 — «вершина». NaN — хвост без полных m баров, неопределённое состояние или ATR (движок → 0.0).
    """
    n, m = len(df), int(horizon)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - m):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        wh, wl = hi[t + 1: t + 1 + m], lo[t + 1: t + 1 + m]
        if d > 0:
            top = bool(wh.max() <= hi[t] + fav_atr * A and wl.min() <= cl[t] - adv_atr * A)
        else:
            top = bool(wl.min() >= lo[t] - fav_atr * A and wh.max() >= cl[t] + adv_atr * A)
        lab[t] = 0.0 if top else 1.0
    return lab


RATCHET_FORMS = ("clip", "tb3", "bin", "path")


def _ratchet_path(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, a: np.ndarray, dd: np.ndarray, step: float, lock: float,
                  H: int, cap: float = 10.0) -> np.ndarray:
    """
    Форма "path" (27.10.2026, порт идеи `trailing_stop_2rr` T14 под механику храповика): «что даст МЕХАНИЧЕСКОЕ продолжение
    отсюда». От цены касания L0 = close[t] по направлению d, в ATR[t]: замок сразу L0 − lock (первое «продолжать» ставит его от
    достигнутого T0); каждая следующая ступень T_k = L0 + k·step переносит замок на T_k − lock; на баре j сначала проверяется замок
    (low ≤ замок → выход по замку, как стоп в бэктесте), затем ступени по high. Метка = (цена выхода − L0)/ATR = k·step − lock при
    выходе по замку, иначе ход к close[t+H] (таймаут); клип [−lock, cap]. Ноль = «закрыться по тейку сейчас» — порог сравнения.
    Отличие от "clip": учитывает несколько ступеней и отдачу после них, т.е. деньги механического храповика, а не первую ступень.
    """
    n = len(cl)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A, L0 = dd[t], a[t], cl[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        k = 0
        lk = L0 - d * lock * A
        val: Optional[float] = None
        for j in range(t + 1, t + 1 + H):
            adv = lo[j] if d > 0 else hi[j]
            fav = hi[j] if d > 0 else lo[j]
            if d * (lk - adv) >= 0:
                val = k * step - lock
                break
            while d * (fav - (L0 + d * (k + 1) * step * A)) >= 0:
                k += 1
                lk = L0 + d * k * step * A - d * lock * A
        if val is None:
            val = d * (cl[t + H] - L0) / A
        lab[t] = float(np.clip(val, -lock, cap))
    return lab


def ratchet_label(df: pd.DataFrame, cross: tuple[int, int, str], step: float = 1.0, lock: float = 1.5,
                  horizon: int = 3, form: str = "clip") -> np.ndarray:
    """
    Храповик тейка (гипотеза пользователя 27.10.2026, модуль `exit_ratchet`): «что даст продолжение за тейком».
    На каждом баре t по направлению состояния d = sign(EMA_short − EMA_long), в ATR14 бара t, от close[t]:
      +step·ATR в сторону d задет РАНЬШЕ −lock·ATR → +step (перенос тейка окупился);
      −lock·ATR раньше (или оба в одном баре) → −lock (замок стопа сработал);
      ни один за H баров → клип(d·(close[t+H] − close[t]) / ATR[t], −lock, +step).
    Формы (`form`, 27.10.2026 — указание пользователя «метка тройной барьер»):
      "clip" — как выше (регрессия в ATR, дефолт);
      "tb3"  — тройной барьер де Прадо с АСИММЕТРИЧНЫМИ барьерами исполнения: +1 (step первым) / −1 (lock первым) / 0 (таймаут);
      "bin"  — 1.0 (step первым) / 0.0 (иначе) — вероятность окупить перенос.
    Барьеры метки = барьеры исполнения храповика (step / lock), правило [[feedback_label_execution_barriers]]:
    модель отвечает ровно на вопрос гейта «переносить ли тейк на step при замке lock». Рыночная метка (все бары с d ≠ 0);
    NaN — хвост без полного окна, неопределённое состояние или ATR (движок → 0.0, запрет #24).
    """
    if form not in RATCHET_FORMS:
        raise ValueError(f"ratchet_label: form {form!r}, допустимы {RATCHET_FORMS}")
    n, H = len(df), int(horizon)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    if form == "path":
        return _ratchet_path(hi, lo, cl, a, dd, float(step), float(lock), H)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A, c0 = dd[t], a[t], cl[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        wh, wl = hi[t + 1: t + 1 + H], lo[t + 1: t + 1 + H]
        up, dn = c0 + d * step * A, c0 - d * lock * A
        if d > 0:
            f_hit, a_hit = wh >= up, wl <= dn
        else:
            f_hit, a_hit = wl <= up, wh >= dn
        fi = int(np.argmax(f_hit)) if f_hit.any() else H + 1
        ai = int(np.argmax(a_hit)) if a_hit.any() else H + 1
        if fi < ai:
            lab[t] = step if form == "clip" else 1.0
        elif ai <= H:
            lab[t] = -lock if form == "clip" else (-1.0 if form == "tb3" else 0.0)
        else:
            lab[t] = float(np.clip(d * (cl[t + H] - c0) / A, -lock, step)) if form == "clip" else 0.0
    return lab


def fwd_ret_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    Метка «доходность за H баров» по направлению состояния (Target Lab `signed_abs_return` в терминах каркаса):
    d·(close[t+H] − close[t]) / ATR[t], клип [−10, 10]. Самая простая метка продолжения — без барьеров; сосед
    `ratchet` для вопроса «нужны ли барьеры метки». NaN — хвост, неопределённое состояние или ATR.
    """
    n, H = len(df), int(horizon)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        lab[t] = float(np.clip(d * (cl[t + H] - cl[t]) / A, -10.0, 10.0))
    return lab


def fwd_eff_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    Метка «эффективность хода вперёд» (Target Lab `forward_efficiency`, Кауфман) по направлению состояния:
    d·(close[t+H] − close[t]) / Σ_{j=1..H} |close[t+j] − close[t+j−1]| ∈ [−1, 1]; путь 0 → 0.0.
    +1 — ход по сделке без откатов (храповику есть что собирать), −1 — чистый ход против; около 0 — пила.
    NaN — хвост или неопределённое состояние.
    """
    n, H = len(df), int(horizon)
    cl = df["close"].to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d = dd[t]
        if d == 0.0:
            continue
        path = float(np.abs(np.diff(cl[t: t + H + 1])).sum())
        lab[t] = 0.0 if path <= 0 else float(np.clip(d * (cl[t + H] - cl[t]) / path, -1.0, 1.0))
    return lab


def fwd_persist_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    Метка «устойчивость режима вперёд» (Target Lab `regime_persistence` T16 в каркасе пары): доля баров t+1…t+H, на которых знак
    спреда MA_short − MA_long равен текущему d, ∈ [0, 1]. «Тренд жив ещё H баров» — вопрос гейта `ma` на будущее. NaN — хвост,
    неопределённое состояние.
    """
    n, H = len(df), int(horizon)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d = dd[t]
        if d == 0.0:
            continue
        lab[t] = float(np.mean(dd[t + 1: t + 1 + H] == d))
    return lab


def fwd_mfe_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    Метка «лучший ход вперёд» (Target Lab `excursion_atr` T13 mode mfe / `dual_barrier` голова MFE): d·(лучшая цена t+1…t+H −
    close[t]) / ATR[t], клип [0, 10]. Сколько ещё даст ход без учёта отдачи (сосед `rmfe` = mfe_net и `rbin`). NaN — хвост,
    неопределённое состояние или ATR.
    """
    n, H = len(df), int(horizon)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        best = hi[t + 1: t + 1 + H].max() if d > 0 else lo[t + 1: t + 1 + H].min()
        lab[t] = float(np.clip(d * (best - cl[t]) / A, 0.0, 10.0))
    return lab


def fwd_dist_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    Метка «будущее расстояние до медленной MA» (Target Lab `ema_distance_atr` T01 в каркасе пары, по направлению состояния):
    d·(close[t+H] − MA_long[t+H]) / ATR[t], клип [−10, 10]. Высокое — цена через H баров всё ещё далеко по сделке от медленной
    средней (тренд цел), около нуля или минус — вернулась к средней. NaN — хвост, неопределённое состояние, ATR или MA.
    """
    n, H = len(df), int(horizon)
    cl = df["close"].to_numpy(float)
    ma = _ma(df["close"], int(cross[1]), str(cross[2])).to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0 or not np.isfinite(ma[t + H]):
            continue
        lab[t] = float(np.clip(d * (cl[t + H] - ma[t + H]) / A, -10.0, 10.0))
    return lab


def fwd_sharpe_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int) -> np.ndarray:
    """
    Метка «Шарп хода вперёд» (Target Lab `forward_sharpe`, prod-победитель PPR по модельному IC) по направлению состояния: среднее /
    стандартное отклонение барных доходностей d·(close[t+j] − close[t+j−1]) / ATR[t], j = 1..H (ddof 0); σ = 0 → 0; клип [−5, 5].
    Высокое — ход по сделке ровный и направленный. При H ≤ 3 метка грубая (3 доходности) — ось H 6 / 12. NaN — хвост, состояние, ATR.
    """
    n, H = len(df), int(horizon)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        r = d * np.diff(cl[t: t + H + 1]) / A
        s = float(r.std())
        lab[t] = 0.0 if s <= 0 else float(np.clip(r.mean() / s, -5.0, 5.0))
    return lab


def fwd_cvar_label(df: pd.DataFrame, cross: tuple[int, int, str], horizon: int, alpha: float = 0.5) -> np.ndarray:
    """
    Метка «хвостовой риск вперёд» (Target Lab `fwd_cvar`, Expected Shortfall) по направлению состояния: средняя из
    худших m = max(1, ceil(alpha·H)) барных доходностей d·(close[t+j] − close[t+j−1]) / ATR[t], j = 1..H; клип [−10, 10].
    Чем выше (ближе к нулю или положительна), тем мельче хвост против сделки — «чем больше, тем лучше», как `mae_fwd`,
    но по закрытиям и по среднему худших баров, а не по одному экстремуму. NaN — хвост, неопределённое состояние или ATR.
    """
    n, H = len(df), int(horizon)
    m = max(1, int(np.ceil(float(alpha) * H)))
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    dd = _state_sign(df, *cross).to_numpy(float)
    lab = np.full(n, np.nan)
    for t in range(n - H):
        d, A = dd[t], a[t]
        if d == 0.0 or not np.isfinite(A) or A <= 0:
            continue
        r = d * np.diff(cl[t: t + H + 1]) / A
        lab[t] = float(np.clip(np.sort(r)[:m].mean(), -10.0, 10.0))
    return lab


def cut_label(df: pd.DataFrame, cross: tuple[int, int, str], mode: str = "cut", sl_mult: float = SL_MULT,
              tp_mult: float = TP_MULT, max_bars: int = MAX_BARS, cost_frac: float = 0.0012,
              horizon: int = 0) -> np.ndarray:
    """
    Метка T-cut: исход r сделки последнего креста c по остатку баров t+1…c+max_bars (формулы исхода 1:1 с
    `_outcome_r` движка: +rr − cost тейк раньше стопа / −1 − cost стоп / клип (close[c+max_bars] − вход)/риск − cost).
    Определена на баре креста (= `_outcome_r(max_bars)`) и на барах живой базовой сделки c+1…c+max_bars−1; иначе 0.0.
    mode="cut_delta" — то же минус исход выхода сейчас по open[t+1] (остаться − выйти). NaN — нет полного окна сделки.
    MLExit v2 (фаза 7, 26.09.2026):
    mode="cut_now" — остаток пути ОТ ТЕКУЩЕЙ ЦЕНЫ: позиция по close[t] с уровнями тейка/стопа сделки сегмента за
                     оставшиеся бары t+1…c+max_bars; R = расстояние от close[t] до уровня стопа; тейк раньше стопа →
                     +min(до тейка / до стопа, CUT_NOW_RR_CAP) − cost, стоп → −1 − cost, таймаут → клип(d·(close[c+max_bars]
                     − close[t]) / R, −1, rr_now) − cost; cost = cost_frac·close[t] / R. Реализованная часть сделки в метку
                     не входит. Только бары живой базовой сделки c+1…c+max_bars−1 (на баре креста 0.0).
    mode="mae_fwd" — `mae_fwd_label` с горизонтом `horizon` (рыночная метка на всех барах).
    MLExit v7 (бриф §15.2, 03.10.2026) — рыночные метки на всех барах, `horizon` = order / m:
    mode="ext"       — `ext_label` (сглаженные экстремумы, cont_ext = −d·s, order = `horizon`);
    mode="top_ahead" — `top_ahead_label` (cont_top = 1 − вершина за m = `horizon` баров).
    """
    if mode == "mae_fwd":
        return mae_fwd_label(df, cross, horizon)
    if mode == "ext":
        return ext_label(df, cross, horizon)
    if mode == "top_ahead":
        return top_ahead_label(df, cross, horizon)
    st = segment_state(df, cross, sl_mult, tp_mult, max_bars)
    n = len(df)
    op = df["open"].to_numpy(float)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    rr = tp_mult / sl_mult
    lab = np.zeros(n, dtype=float)
    cs, ds, alive = st["c"], st["d"], st["alive_tp"]
    for t in range(n):
        c = int(cs[t])
        if c < 0:
            continue
        if not (t == c or alive[t]):
            continue
        if mode == "cut_now" and t == c:          # на баре креста цены входа ещё нет — остатка пути от сделки нет
            continue
        if c + max_bars + 1 > n - 1:              # как `range(n - horizon - 1)` движка: окна сделки нет
            lab[t] = np.nan
            continue
        d = ds[t]
        risk = sl_mult * a[c]
        if not np.isfinite(risk) or risk <= 0:
            continue
        entry = op[c + 1]
        if mode == "cut_now":
            p0 = close[t]
            tp_lvl, sl_lvl = entry + d * tp_mult * a[c], entry - d * risk
            r_now, rw_now = d * (p0 - sl_lvl), d * (tp_lvl - p0)
            if not (r_now > 0 and rw_now > 0):     # закрытие за уровнем (задет интрабарно раньше) — не определено
                continue
            rr_now = min(rw_now / r_now, CUT_NOW_RR_CAP)
            c_r = cost_frac * p0 / r_now
            hi = high[t + 1: c + 1 + max_bars]
            lo = low[t + 1: c + 1 + max_bars]
            rem = len(hi)
            tp_h = (hi >= tp_lvl) if d > 0 else (lo <= tp_lvl)
            sl_h = (lo <= sl_lvl) if d > 0 else (hi >= sl_lvl)
            tp_i = int(np.argmax(tp_h)) if tp_h.any() else rem + 1
            sl_i = int(np.argmax(sl_h)) if sl_h.any() else rem + 1
            if tp_i < sl_i:
                lab[t] = rr_now - c_r
            elif sl_i <= rem:
                lab[t] = -1.0 - c_r
            else:
                lab[t] = float(np.clip(d * (close[c + max_bars] - p0) / r_now, -1.0, rr_now)) - c_r
            continue
        cost_r = cost_frac * entry / risk
        hi = high[t + 1: c + 1 + max_bars]
        lo = low[t + 1: c + 1 + max_bars]
        rem = len(hi)
        if d > 0:
            tp_hits = hi >= entry + tp_mult * a[c]
            sl_hits = lo <= entry - risk
            end_r = (close[c + max_bars] - entry) / risk
        else:
            tp_hits = lo <= entry - tp_mult * a[c]
            sl_hits = hi >= entry + risk
            end_r = (entry - close[c + max_bars]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else rem + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else rem + 1
        if tp_i < sl_i:
            v = rr - cost_r
        elif sl_i <= rem:
            v = -1.0 - cost_r
        else:
            v = float(np.clip(end_r, -1.0, rr)) - cost_r
        if mode == "cut_delta":
            now_r = d * (op[t + 1] - entry) / risk        # выход сейчас: по открытию следующей свечи
            v = v + cost_r - now_r                        # издержки платятся в обоих путях — сокращаются
        lab[t] = v
    return lab


def placebo_uniform(dates: pd.Series, seed: int) -> np.ndarray:
    """Плацебо предсказания головы выхода: равномерный шум U(0, 1), детерминированный по (сид, время бара) —
    одинаковый в любом срезе датафрейма (обучающие окна, бэктест, live). Хэш splitmix64."""
    # секунды эпохи через Timedelta — не зависит от единицы хранения datetime64 (ms/ns, урок unit-бага pandas)
    secs = (pd.Series(pd.to_datetime(dates, utc=True)) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    ts = secs.to_numpy().astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        z = ts ^ np.uint64((int(seed) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)
