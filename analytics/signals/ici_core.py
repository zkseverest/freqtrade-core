"""
ICI — «импульс → коррекция → импульс»: единая точка истины слоёв и событий восьми сетапов
(журнал `user-data-ai/strategies/ICI_Research.md`, §1a–§1b; ступень 0 — события без денег).

Правила модуля:
  * только pandas / numpy; формулы индикаторов — из `mr_core` (EMA / Wilder те же, что у стенда MR и движка);
  * все условия — по закрытым барам (shift ≥ 0); режим — по закрытым дням со сдвигом на день
    (как `mr_core.daily_trend`); вход — по open следующего бара (учитывается в раннере);
  * пивоты ZigZag — только подтверждённые (`conf_idx`, `analytics/waves/zigzag.py`);
  * зоны FVG / OB и «равные экстремумы» — формулы `analytics/feature_lab/features/smart_money.py`
    (пороги импортируются оттуда, чтобы не разъезжаться);
  * **знаковое пространство**: каждый сетап описан один раз для лонга (импульс 1 — вверх, коррекция — вниз,
    триггер — возобновление вверх). Шорт = те же правила на зеркальных рядах: hi = −low, lo = −high,
    close = −close, open = −open. ATR, объём и дневной ATR — без знака. RSI(−close) = 100 − RSI(close), поэтому
    зоны RSI лонга [40, 55] и триггер «вверх через 50» зеркально равны зонам шорта [45, 60] и «вниз через 50».

Детекторы возвращают по каждому варианту пару булевых массивов (trig, armed):
  trig  — бары, на закрытии которых срабатывает триггер (событие; вход по open следующего бара);
  armed — бары состояния «режим + коррекция» (популяция для плацебо (б) — случайный бар внутри окна).
Режим накладывается снаружи (раннер), чтобы варианты режима считались одними и теми же детекторами.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from analytics.feature_lab.features import smart_money as sm
from analytics.signals import mr_core as mc
from analytics.signals import outside_bar_long, outside_bar_short, pinbar_long, pinbar_short, ppr_long, ppr_short
from analytics.waves.zigzag import zigzag_atr

REGIMES = ("ema50_200", "hi90_25", "ema20_50", "off")
HOLD_BARS: int = 24          # 48 ч на 2h: горизонт оценки и минимальный зазор между событиями (одна позиция на пару)
COST_RT: float = 0.0012      # издержки за круг (0.06 % / сторона: комиссия + проскальзывание), доля цены

Det = Dict[str, Tuple[np.ndarray, np.ndarray]]


# ----------------------------------------------------------------------------------------------
# Вспомогательные
# ----------------------------------------------------------------------------------------------
def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """Сдвиг массива на k баров назад (NaN в начале); только k ≥ 1."""
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k]
    return out


def _shift_bool(m: np.ndarray, k: int) -> np.ndarray:
    """Сдвиг булевого массива на k баров (False в начале)."""
    out = np.zeros(len(m), dtype=bool)
    out[k:] = m[:-k]
    return out


def _roll_max(a: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(a).rolling(w, min_periods=w).max().to_numpy()


def _roll_min(a: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(a).rolling(w, min_periods=w).min().to_numpy()


def _roll_argmax_abs(a: np.ndarray, w: int) -> np.ndarray:
    """Абсолютный индекс максимума в окне [t−w+1, t] (NaN до прогрева)."""
    pos = pd.Series(a).rolling(w, min_periods=w).apply(np.argmax, raw=True).to_numpy()
    return np.arange(len(a)) - w + 1 + pos


def _run_len(m: np.ndarray) -> np.ndarray:
    """Длина серии подряд идущих True, заканчивающейся на баре t (0, если на t False)."""
    idx = np.arange(len(m))
    last_false = np.maximum.accumulate(np.where(~m, idx, -1))
    return np.where(m, idx - last_false, 0)


def _last_true_idx(m: np.ndarray) -> np.ndarray:
    """Индекс последнего True не позже t (−1, если не было)."""
    return np.maximum.accumulate(np.where(m, np.arange(len(m)), -1))


def _nan_false(x: np.ndarray) -> np.ndarray:
    """Булев массив из сравнения с NaN → False (numpy уже так делает, но явно для читаемости)."""
    return np.asarray(x, dtype=bool)


# ----------------------------------------------------------------------------------------------
# Дневной слой (режим, дневной ATR) — закрытые дни, сдвиг на день, проекция на бары ТФ
# ----------------------------------------------------------------------------------------------
def _daily(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["open", "high", "low", "close"]]
        .dropna()
        .resample("1D")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )


def daily_regime_states(df: pd.DataFrame) -> pd.DataFrame:
    """Дневные состояния режима (+1 аптренд / −1 даунтренд / 0 нет / NaN прогрев) по ЗАКРЫТЫМ дням.

    Колонки: ema50_200, ema20_50, hi90_25 (закрытие ниже максимума 90 дней на ≥ 25 % → −1; выше минимума
    90 дней на ≥ 33 % → +1; оба или ни одно → 0). Значение дня D известно с 00:00 дня D+1 (shift(1)).
    """
    d = _daily(df)
    out = pd.DataFrame(index=d.index)
    e20, e50, e200 = mc.ema(d["close"], 20), mc.ema(d["close"], 50), mc.ema(d["close"], 200)
    s = np.where(e50 > e200, 1.0, -1.0)
    out["ema50_200"] = np.where(e50.isna() | e200.isna(), np.nan, s)
    s = np.where(e20 > e50, 1.0, -1.0)
    out["ema20_50"] = np.where(e20.isna() | e50.isna(), np.nan, s)
    hi90 = d["high"].rolling(90, min_periods=90).max()
    lo90 = d["low"].rolling(90, min_periods=90).min()
    down = d["close"] <= 0.75 * hi90
    up = d["close"] >= lo90 / 0.75
    s = np.where(down & ~up, -1.0, np.where(up & ~down, 1.0, 0.0))
    out["hi90_25"] = np.where(hi90.isna(), np.nan, s)
    return out.shift(1)


def project_daily(daily: pd.DataFrame | pd.Series, index: pd.Index) -> pd.DataFrame | pd.Series:
    """Проекция дневного ряда (уже со сдвигом) на бары ТФ (ffill)."""
    return daily.reindex(index, method="ffill")


def daily_atr(df: pd.DataFrame) -> pd.Series:
    """Дневной ATR14 по закрытым дням со сдвигом на день, спроецированный на бары ТФ."""
    d = _daily(df)
    return project_daily(mc.atr(d, 14).shift(1), df.index)


# ----------------------------------------------------------------------------------------------
# Контекст пары для одной стороны (знаковое пространство)
# ----------------------------------------------------------------------------------------------
def candle_any(df: pd.DataFrame, sgn: int) -> np.ndarray:
    """Разворотная свеча в сторону сделки: PPR / пин-бар / outside bar из библиотеки `analytics/signals`."""
    mods = (ppr_long, pinbar_long, outside_bar_long) if sgn > 0 else (ppr_short, pinbar_short, outside_bar_short)
    m = None
    for mod in mods:                                   # модули библиотеки: одна функция compute(df) → bool Series
        s = mod.compute(df).fillna(False).astype(bool)
        m = s if m is None else (m | s)
    return m.to_numpy(dtype=bool)


def build_context(df: pd.DataFrame, sgn: int, tf: str = "2h", zz_thr: float = 2.0) -> Dict:
    """Все ряды, нужные детекторам, для одной стороны (sgn = +1 лонг, −1 шорт)."""
    bpd = mc.bars_per_day(tf)
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    atr14 = mc.atr(df, 14)
    atr3 = mc.atr(df, 3)
    if sgn > 0:
        hi, lo, cl, op = h, l, c, o
    else:
        hi, lo, cl, op = -l, -h, -c, -o
    ctx: Dict = {
        "n": len(df), "sgn": sgn, "bpd": bpd, "index": df.index,
        "df": df, "tf": tf,                              # цикл 2 (S12–S15: дневные уровни, каркасы mr_core); ряды S1–S8 не меняются
        "o": o.to_numpy(float), "c": c.to_numpy(float), "vol": df["volume"].to_numpy(float),
        "hi": hi.to_numpy(float), "lo": lo.to_numpy(float), "cl": cl.to_numpy(float), "op": op.to_numpy(float),
        "atr": atr14.to_numpy(float), "atr3": atr3.to_numpy(float), "atr_d": daily_atr(df).to_numpy(float),
        "ema5": mc.ema(cl, 5).to_numpy(float), "ema10": mc.ema(cl, 10).to_numpy(float),
        "ema20": mc.ema(cl, 20).to_numpy(float), "ema50": mc.ema(cl, 50).to_numpy(float),
        "rsi": mc.rsi(cl, 14).to_numpy(float), "er12": mc.efficiency_ratio(cl, 12).to_numpy(float),
        "vol_ma20": df["volume"].rolling(20, min_periods=20).mean().to_numpy(float),
        "vol_rank": mc.rolling_rank(atr14 / c, 365 * bpd, 90 * bpd).to_numpy(float),
        "candle": candle_any(df, sgn),
    }
    zz_df = pd.DataFrame({"high": ctx["hi"], "low": ctx["lo"], "close": ctx["cl"], "atr": ctx["atr"]})
    ctx["zz"] = zigzag_atr(zz_df, zz_thr, "hl").reset_index(drop=True)
    return ctx


def _bos(ctx: Dict, k: int = 3) -> np.ndarray:
    """T-BOS: закрытие выше максимума последних k баров (пробой локальной структуры коррекции)."""
    return _nan_false(ctx["cl"] > _shift(_roll_max(ctx["hi"], k), 1))


def _vol_ok(ctx: Dict, k: float = 1.3) -> np.ndarray:
    """Подтверждение объёмом: объём бара ≥ k × MA20 объёма."""
    return _nan_false(ctx["vol"] >= k * ctx["vol_ma20"])


# ----------------------------------------------------------------------------------------------
# S1 «Провал пика»
# ----------------------------------------------------------------------------------------------
def det_s1(ctx: Dict, L: int = 20, B: float = 3.0) -> Det:
    """Коррекция: от максимума за L дней цена ушла вниз на ≥ B дневных ATR (знаковое: отскок ≥ B ATR_d).
    Триггер: бар обновил минимум коррекции и закрылся выше максимума предыдущего бара (провал пика отскока)."""
    n, hi, lo, cl, atr_d = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr_d"]
    W = L * ctx["bpd"]
    ref_idx = _shift(_roll_argmax_abs(hi, W), 1)          # максимум окна, закончившегося на t−1
    ref_hi = _shift(_roll_max(hi, W), 1)
    pb = (ref_hi - lo) / atr_d
    armed = _nan_false(pb >= B)
    trig = np.zeros(n, dtype=bool)
    run_min, prev_r = np.inf, -1
    for t in range(1, n):
        if np.isnan(ref_idx[t]):
            continue
        r = int(ref_idx[t])
        if r != prev_r:                                    # опорный максимум сменился — пересчитать минимум коррекции
            seg = lo[r + 1:t]
            run_min = float(seg.min()) if len(seg) else np.inf
            prev_r = r
        if armed[t] and lo[t] < run_min and cl[t] > hi[t - 1]:
            trig[t] = True
        if lo[t] < run_min:
            run_min = lo[t]
    below10 = _run_len(_nan_false(cl < ctx["ema10"]))
    trig_ema10 = armed & _nan_false(cl > ctx["ema10"]) & (_shift(below10.astype(float), 1) >= 6)
    rsi = ctx["rsi"]
    trig_rsi = armed & _nan_false(rsi > 40) & _nan_false(_shift(rsi, 1) <= 40) & _nan_false(_shift(_roll_min(rsi, 12), 1) < 35)
    return {
        "S1_peak_fail": (trig, armed),
        "S1_ema10": (trig_ema10, armed),
        "S1_rsi40": (trig_rsi, armed),
        "S1_bos3": (armed & _bos(ctx, 3), armed),
        "S1_vol": (trig & _vol_ok(ctx), armed),
    }


# ----------------------------------------------------------------------------------------------
# S2 «Откат к средней»
# ----------------------------------------------------------------------------------------------
def det_s2(ctx: Dict, W: int = 24, K: float = 6.0, depth: float = 0.7, win: int = 6, above_min: int = 6) -> Det:
    """Импульс: ход ≥ K ATR за W баров в одном из последних 12 баров и ≥ above_min закрытий над EMA20 подряд.
    Коррекция: первое касание EMA20 (lo ≤ EMA20), глубина ≤ depth диапазона импульса, закрытие не ниже EMA50.
    Триггер: в окне win баров после касания — первое закрытие выше максимума предыдущего бара."""
    n, hi, lo, cl = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"]
    atr, e5, e20, e50 = ctx["atr"], ctx["ema5"], ctx["ema20"], ctx["ema50"]
    imp = cl - _shift(cl, W)
    imp_recent = _nan_false(_roll_max(imp, 12) >= K * atr)
    above_run = _run_len(_nan_false(cl > e20)).astype(float)
    rng_hi, rng_lo = _roll_max(hi, W), _roll_min(lo, W)
    depth_ok = _nan_false((rng_hi - lo) <= depth * (rng_hi - rng_lo))
    touch = _nan_false(lo <= e20) & (_shift(above_run, 1) >= above_min) & imp_recent & _nan_false(cl >= e50) & depth_ok
    last_touch = _last_true_idx(touch)
    since = np.arange(n) - last_touch
    armed = (last_touch >= 0) & (since <= win) & _nan_false(cl >= e50)
    after = armed & (since >= 1)
    trig = after & _nan_false(cl > _shift(hi, 1))
    trig_ema5 = after & _nan_false(cl > e5) & _nan_false(_shift(cl, 1) <= _shift(e5, 1))
    trig_candle = armed & (since <= 2) & ctx["candle"]
    return {
        "S2_ma_pullback": (trig, armed),
        "S2_ema5": (trig_ema5, armed),
        "S2_candle": (trig_candle, armed),
        "S2_bos3": (after & _bos(ctx, 3), armed),
        "S2_vol": (trig & _vol_ok(ctx), armed),
    }


# ----------------------------------------------------------------------------------------------
# S3 «Флаг»
# ----------------------------------------------------------------------------------------------
def det_s3(ctx: Dict, pole_w: int = 12, K: float = 6.0, er_min: float = 0.6, cons_min: int = 6, cons_max: int = 24,
           depth: float = 0.5, quiet_q: float = 0.8) -> Det:
    """Древко: за ≤ pole_w баров ход ≥ K ATR с ER ≥ er_min, текущий бар — максимум окна. Полотно: cons_min…cons_max
    баров без нового максимума, не глубже depth древка, последние 3 минимума ниже первых 3 (дрейф против древка).
    Триггер: закрытие выше максимума полотна; квалификатор — сжатие ATR3 / ATR14 ≤ quiet_q на предыдущем баре."""
    n, hi, lo, cl, atr = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr"]
    pole_len = hi - _roll_min(lo, pole_w)
    is_top = _nan_false(hi >= _roll_max(hi, pole_w))
    pole_ok = _nan_false(pole_len >= K * atr) & _nan_false(ctx["er12"] >= er_min) & is_top
    quiet = _nan_false(ctx["atr3"] / atr <= quiet_q)
    armed = np.zeros(n, dtype=bool)
    base = np.zeros(n, dtype=bool)
    p, plen = -1, 0.0
    for t in range(n):
        if p >= 0:
            k = t - p
            if k > cons_max or lo[t] < hi[p] - depth * plen:
                p = -1
            else:
                if k - 1 >= cons_min:
                    armed[t] = True
                    cons_hi = hi[p + 1:t].max()
                    drift = lo[t - 3:t].min() < lo[p + 1:p + 4].min()
                    if cl[t] > cons_hi and drift:
                        base[t] = True
                        p = -1
                        continue
                if hi[t] > hi[p]:
                    p = -1
        if p < 0 and pole_ok[t]:
            p, plen = t, pole_len[t]
    trig = base & _shift_bool(quiet, 1)
    return {
        "S3_flag": (trig, armed),
        "S3_noquiet": (base, armed),
        "S3_vol": (trig & _vol_ok(ctx), armed),
        "S3_bos3": (armed & _bos(ctx, 3), armed),
    }


# ----------------------------------------------------------------------------------------------
# S4 «Крюк 1-2-3» на подтверждённых пивотах ZigZag
# ----------------------------------------------------------------------------------------------
def det_s4(ctx: Dict, imp_min: float = 4.0, d_lo: float = 0.3, d_hi: float = 0.8, wait: int = 48) -> Det:
    """Импульс: отрезок P0 (пивот-минимум) → P1 (пивот-максимум) ≥ imp_min ATR. Коррекция: P1 → P2 (пивот-минимум)
    глубиной d_lo…d_hi импульса (P2 выше P0). (а) триггер — бар подтверждения P2; (б) — первое закрытие выше P1
    в течение wait баров после подтверждения."""
    n, cl, atr = ctx["n"], ctx["cl"], ctx["atr"]
    zz = ctx["zz"]
    armed_a, trig_a = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    armed_b, trig_b = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    kind, price, idx, conf = zz["kind"].to_numpy(), zz["price"].to_numpy(float), zz["idx"].to_numpy(int), zz["conf_idx"].to_numpy(int)
    for j in range(2, len(zz)):
        if kind[j] != -1 or kind[j - 1] != 1 or kind[j - 2] != -1:
            continue
        i1, c1, c2 = idx[j - 1], conf[j - 1], conf[j]
        imp_len = price[j - 1] - price[j - 2]
        a = atr[i1]
        if not (np.isfinite(a) and imp_len >= imp_min * a) or c2 >= n:
            continue
        # окно «коррекция после подтверждённого максимума» для плацебо (б): с бара подтверждения P1 (c1) до бара
        # подтверждения P2 (c2) включительно, БЕЗ условия на глубину — она известна только на c2 (иначе окно
        # «знает будущее»: правка 20.10 после первого прогона, где плацебо S4a было завышено на +0.4 ATR)
        armed_a[c1:c2 + 1] = True
        depth = (price[j - 1] - price[j]) / imp_len
        if not (d_lo <= depth <= d_hi):
            continue
        trig_a[c2] = True
        end = min(n, c2 + 1 + wait)
        seg = cl[c2 + 1:end]
        hits = np.flatnonzero(seg > price[j - 1])
        if len(hits):
            s = c2 + 1 + hits[0]
            armed_b[c2 + 1:s + 1] = True
            trig_b[s] = True
        else:
            armed_b[c2 + 1:end] = True
    return {"S4a_hook_pivot": (trig_a, armed_a), "S4b_hook_break": (trig_b, armed_b)}


# ----------------------------------------------------------------------------------------------
# S5 «Истощение по моментуму» (RSI-откат по тренду) + триггеры-дивергенции
# ----------------------------------------------------------------------------------------------
def det_s5(ctx: Dict, W: int = 24, hot: float = 70.0, z_lo: float = 40.0, z_hi: float = 55.0, run_min: int = 3,
           cross: float = 50.0) -> Det:
    """Импульс моментума: RSI14 ≥ hot в окне W баров (до последних 3). Коррекция: RSI в зоне [z_lo, z_hi] ≥ run_min
    баров при закрытии не ниже EMA50. Триггер: RSI вверх через cross. Дивергенции — по локальным минимумам (5 баров,
    подтверждение на 2-м баре): обычная (цена ниже, RSI выше) / скрытая (цена выше, RSI ниже) + закрытие выше hi[t−1]."""
    n, hi, lo, cl, rsi, e50 = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["rsi"], ctx["ema50"]
    hot_recent = _nan_false(_shift(_roll_max(rsi, W), 3) >= hot)
    in_zone = _nan_false(rsi >= z_lo) & _nan_false(rsi <= z_hi)
    zrun = _run_len(in_zone)
    armed = (zrun >= run_min) & hot_recent & _nan_false(cl >= e50)
    arm_prev = _shift_bool(armed, 1)
    rsi_prev = _shift(rsi, 1)
    trig50 = arm_prev & _nan_false(rsi > cross) & _nan_false(rsi_prev <= cross)
    trig55 = arm_prev & _nan_false(rsi > z_hi) & _nan_false(rsi_prev <= z_hi)
    up_bar = _nan_false(cl > _shift(hi, 1))
    trig_bar = arm_prev & up_bar
    # дивергенции: локальный минимум на t−2 (строгий минимум 5 баров), подтверждён на t
    piv = np.zeros(n, dtype=bool)
    for t in range(4, n):
        m = lo[t - 2]
        if m < lo[t - 4] and m < lo[t - 3] and m < lo[t - 1] and m < lo[t]:
            piv[t] = True
    armed_div = hot_recent & _nan_false(cl >= e50)
    trig_reg, trig_hid = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    pivots = np.flatnonzero(piv)
    for a, b in zip(pivots[:-1], pivots[1:]):
        if b - a > W or not armed_div[b] or not up_bar[b]:
            continue
        pa, pb_, ra, rb = lo[a - 2], lo[b - 2], rsi[a - 2], rsi[b - 2]
        if np.isnan(ra) or np.isnan(rb):
            continue
        if pb_ < pa and rb > ra:
            trig_reg[b] = True
        elif pb_ > pa and rb < ra:
            trig_hid[b] = True
    return {
        "S5_rsi_pb": (trig50, armed),
        "S5_rsi55": (trig55, armed),
        "S5_bar": (trig_bar, armed),
        "S5_div_reg": (trig_reg, armed_div),
        "S5_div_hid": (trig_hid, armed_div),
    }


# ----------------------------------------------------------------------------------------------
# S6 «Сжатие на конце коррекции»
# ----------------------------------------------------------------------------------------------
def det_s6(ctx: Dict, W: int = 24, K: float = 6.0, cmin: int = 3, cmax: int = 24, quiet_q: float = 0.8) -> Det:
    """Импульс: ход ≥ K ATR за W баров внутри последних W баров; коррекция: cmin…cmax баров с максимума окна, цена в полосе
    EMA10–EMA20 (lo ≤ EMA10, close ≥ EMA20). Триггер: внутренний бар (или NR4) на t−1 при сжатии ATR3/ATR14 ≤ quiet_q,
    затем закрытие выше его максимума."""
    hi, lo, cl, atr = ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr"]
    imp = cl - _shift(cl, W)
    imp_recent = _nan_false(_roll_max(imp, W) >= K * atr)
    since_hi = np.arange(ctx["n"]) - _roll_argmax_abs(hi, W)          # баров с максимума окна W
    band = _nan_false(lo <= ctx["ema10"]) & _nan_false(cl >= ctx["ema20"])
    armed = imp_recent & _nan_false(since_hi >= cmin) & _nan_false(since_hi <= cmax) & band
    inside = _nan_false(hi <= _shift(hi, 1)) & _nan_false(lo >= _shift(lo, 1))
    rng = hi - lo
    nr4 = _nan_false(rng <= _roll_min(rng, 4))
    quiet = _nan_false(ctx["atr3"] / atr <= quiet_q)
    brk = _nan_false(cl > _shift(hi, 1))
    return {
        "S6_inside_sq": (_shift_bool(armed & inside & quiet, 1) & brk, armed),
        "S6_nr4": (_shift_bool(armed & nr4 & quiet, 1) & brk, armed),
        "S6_noquiet": (_shift_bool(armed & inside, 1) & brk, armed),
    }


# ----------------------------------------------------------------------------------------------
# S7 «Зона импульса» (FVG / order block)
# ----------------------------------------------------------------------------------------------
def det_s7(ctx: Dict, body_k: float = sm._MIN_IMPULSE_ATR, age_max: int = sm._FVG_LOOK_BACK, win: int = 6) -> Det:
    """Зона FVG: lo[t] > hi[t−2] при импульсном среднем баре (тело ≥ body_k ATR) → [hi[t−2], lo[t]];
    зона OB: импульсный бар (тело ≥ body_k ATR) после встречной свечи → диапазон встречной свечи.
    Коррекция: касание зоны (lo ≤ верх) без закрытия под ней; триггер: закрытие выше верха зоны в окне win баров."""
    n, hi, lo, cl, op, atr = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["op"], ctx["atr"]
    body = cl - op
    fvg_new = _nan_false(lo > _shift(hi, 2)) & _nan_false(_shift(body, 1) >= body_k * _shift(atr, 1))
    ob_new = _nan_false(body >= body_k * atr) & _nan_false(_shift(cl, 1) < _shift(op, 1))
    out: Det = {}
    armed_any = np.zeros(n, dtype=bool)
    for name, new in (("fvg", fvg_new), ("ob", ob_new)):
        armed, trig = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        bot = top = np.nan
        created, touched = -1, -1
        for t in range(2, n):
            if created >= 0:
                if t - created > age_max or cl[t] < bot:
                    created = -1
                else:
                    if touched < 0 and lo[t] <= top:
                        touched = t
                    if touched >= 0:
                        if t - touched <= win:
                            armed[t] = True
                            if cl[t] > top:
                                trig[t] = True
                                created = -1
                        else:
                            created = -1
            if new[t]:
                if name == "fvg":
                    bot, top = hi[t - 2], lo[t]
                else:
                    bot, top = lo[t - 1], hi[t - 1]
                created, touched = t, -1
        out[f"S7_{name}"] = (trig, armed)
        armed_any |= armed
    out["S7_any_bos3"] = (armed_any & _bos(ctx, 3), armed_any)
    out["S7_any_candle"] = (armed_any & ctx["candle"], armed_any)
    return out


# ----------------------------------------------------------------------------------------------
# S8 «Свип структуры»
# ----------------------------------------------------------------------------------------------
def det_s8(ctx: Dict, depth_max: float = 1.0, win: int = 6, eq_w: int = 20, eq_tol: float = sm._EQ_TOL) -> Det:
    """Уровень: последний подтверждённый пивот-минимум ZigZag (известный к t−1) или кластер равных минимумов
    (≥ 2 минимума в допуске eq_tol от минимума окна eq_w). Свип: lo < уровень на ≤ depth_max ATR и закрытие выше
    уровня. Триггер: закрытие выше максимума бара свипа в окне win баров; «ранний» — сам бар свипа."""
    n, hi, lo, cl, atr, c = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr"], ctx["c"]
    zz = ctx["zz"]
    pl = zz[zz["kind"] == -1].sort_values("conf_idx")
    conf, price = pl["conf_idx"].to_numpy(int), pl["price"].to_numpy(float)
    level_swing = np.full(n, np.nan)
    if len(conf):
        pos = np.searchsorted(conf, np.arange(n) - 1, side="right") - 1      # последний пивот с conf ≤ t−1
        ok = pos >= 0
        level_swing[ok] = price[pos[ok]]
    wmin = _shift(_roll_min(lo, eq_w), 1)
    tol = eq_tol * c                                   # допуск «равных» минимумов — доля цены бара (как в smart_money)
    cnt_arr = np.full(n, np.nan)                       # число минимумов окна [t−eq_w, t−1] в допуске от минимума окна
    for t in range(eq_w, n):
        w = lo[t - eq_w:t]
        cnt_arr[t] = np.sum(np.abs(w - w.min()) <= tol[t])
    level_eql = np.where(_nan_false(cnt_arr >= 2), wmin, np.nan)
    out: Det = {}
    for name, level in (("swing", level_swing), ("eql", level_eql)):
        sweep = _nan_false(lo < level) & _nan_false(lo >= level - depth_max * atr) & _nan_false(cl > level) & _nan_false(_shift(cl, 1) > level)
        armed, trig = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        for t0 in np.flatnonzero(sweep):
            end = min(n, t0 + 1 + win)
            seg = cl[t0 + 1:end]
            hits = np.flatnonzero(seg > hi[t0])
            s = t0 + 1 + hits[0] if len(hits) else end - 1
            armed[t0 + 1:s + 1] = True
            if len(hits):
                trig[s] = True
        out[f"S8_{name}"] = (trig, armed)
        if name == "swing":
            out["S8_early"] = (sweep, sweep)
    return out


DETECTORS: Dict[str, Callable[[Dict], Det]] = {
    "S1": det_s1, "S2": det_s2, "S3": det_s3, "S4": det_s4, "S5": det_s5, "S6": det_s6, "S7": det_s7, "S8": det_s8,
}


def all_setups(ctx: Dict) -> Det:
    """Все сетапы и варианты триггеров для одной стороны."""
    out: Det = {}
    for f in DETECTORS.values():
        out.update(f(ctx))
    # соседи опорных значений из §1a (редкие сетки): S1 — отскок ≥ 2 дневных ATR; S3 — древко ≥ 4 ATR
    d1 = det_s1(ctx, B=2.0)
    out["S1_peak_fail_b2"] = d1["S1_peak_fail"]
    out["S1_bos3_b2"] = d1["S1_bos3"]
    d3 = det_s3(ctx, K=4.0)
    out["S3_flag_k4"] = d3["S3_flag"]
    out["S3_noquiet_k4"] = d3["S3_noquiet"]
    return out


# ----------------------------------------------------------------------------------------------
# Оценка хода после события (только для анализа ступени 0 — здесь будущие бары использовать МОЖНО)
# ----------------------------------------------------------------------------------------------
def forward_all(ctx: Dict, horizons: Tuple[int, ...] = (6, 12, 24), hold: int = HOLD_BARS) -> Dict[str, np.ndarray]:
    """Ход в ATR14 (со знаком стороны) от open следующего бара до закрытия через h баров, MFE / MAE за hold баров,
    издержки круга в ATR. Для каждого бара t (как потенциальной точки события). NaN там, где горизонта нет."""
    n, cl, hi, lo, op, atr, o = ctx["n"], ctx["cl"], ctx["hi"], ctx["lo"], ctx["op"], ctx["atr"], ctx["o"]
    entry = np.full(n, np.nan)
    entry[:-1] = op[1:]
    out: Dict[str, np.ndarray] = {}
    for h in horizons:
        f = np.full(n, np.nan)
        f[:-h] = cl[h:]
        out[f"fwd{h}"] = (f - entry) / atr
    mfe, mae = np.full(n, np.nan), np.full(n, np.nan)
    hi_f = pd.Series(hi[::-1]).rolling(hold, min_periods=hold).max().to_numpy()[::-1]   # max(hi[t..t+hold−1])
    lo_f = pd.Series(lo[::-1]).rolling(hold, min_periods=hold).min().to_numpy()[::-1]
    mfe[:-1] = (hi_f[1:] - entry[:-1]) / atr[:-1]
    mae[:-1] = (entry[:-1] - lo_f[1:]) / atr[:-1]
    out["mfe"], out["mae"] = mfe, mae
    cost = np.full(n, np.nan)
    cost[:-1] = COST_RT * o[1:] / atr[:-1]
    out["cost"] = cost
    out["valid"] = np.isfinite(out[f"fwd{max(horizons)}"]) & np.isfinite(mfe) & np.isfinite(cost)
    return out


# ----------------------------------------------------------------------------------------------
# Уровни сделки для стенда денег (ступень 1) и движка freqtrade — одна точка истины (#43).
# Добавлено 20.10 фабрикой ICI; детекторы выше не менялись (регрессия ступени 0 по md5 events.csv).
# Все уровни — в знаковом пространстве (лонг-описание): «экстремум коррекции» = минимум, тейк — выше входа.
# ----------------------------------------------------------------------------------------------
def levels_s1(ctx: Dict, L: int = 20) -> Dict[str, np.ndarray]:
    """S1: экстремум коррекции = минимум lo с опорного максимума окна L дней по бар t включительно (тот же
    бегущий минимум, что в `det_s1`); тейк «у начала коррекции» = опорный максимум окна (известен к t−1)."""
    n, hi, lo = ctx["n"], ctx["hi"], ctx["lo"]
    W = L * ctx["bpd"]
    ref_idx = _shift(_roll_argmax_abs(hi, W), 1)
    ref_hi = _shift(_roll_max(hi, W), 1)
    corr = np.full(n, np.nan)
    run_min, prev_r = np.inf, -1
    for t in range(1, n):
        if np.isnan(ref_idx[t]):
            continue
        r = int(ref_idx[t])
        if r != prev_r:
            seg = lo[r + 1:t]
            run_min = float(seg.min()) if len(seg) else np.inf
            prev_r = r
        if lo[t] < run_min:
            run_min = lo[t]
        corr[t] = run_min
    return {"corr_ext": corr, "take": ref_hi}


def levels_s4(ctx: Dict, imp_min: float = 4.0, d_lo: float = 0.3, d_hi: float = 0.8, wait: int = 48) -> Dict[str, np.ndarray]:
    """S4: на барах окон структуры (подтверждение P1 … подтверждение P2 … конец ожидания (б)) — экстремум
    коррекции (бегущий минимум lo с бара после P1) и длина импульса P0→P1; на барах-триггерах (а) / (б) —
    значения своей структуры (перекрывают окна более поздних структур). Отбор структур — как в `det_s4`."""
    n, lo, cl, atr = ctx["n"], ctx["lo"], ctx["cl"], ctx["atr"]
    zz = ctx["zz"]
    corr, imp = np.full(n, np.nan), np.full(n, np.nan)
    kind, price, idx, conf = zz["kind"].to_numpy(), zz["price"].to_numpy(float), zz["idx"].to_numpy(int), zz["conf_idx"].to_numpy(int)
    trig_vals = []
    for j in range(2, len(zz)):
        if kind[j] != -1 or kind[j - 1] != 1 or kind[j - 2] != -1:
            continue
        i1, c1, c2 = idx[j - 1], conf[j - 1], conf[j]
        imp_len = price[j - 1] - price[j - 2]
        a = atr[i1]
        if not (np.isfinite(a) and imp_len >= imp_min * a) or c2 >= n:
            continue
        end = min(n, c2 + 1 + wait)
        run = np.minimum.accumulate(lo[i1 + 1:end])                 # run[k − i1 − 1] = min(lo[i1+1..k])
        corr[c1:end] = run[c1 - i1 - 1:]
        imp[c1:end] = imp_len
        depth = (price[j - 1] - price[j]) / imp_len
        if not (d_lo <= depth <= d_hi):
            continue
        trig_vals.append((c2, run[c2 - i1 - 1], imp_len))
        hits = np.flatnonzero(cl[c2 + 1:end] > price[j - 1])
        if len(hits):
            s = c2 + 1 + hits[0]
            trig_vals.append((s, run[s - i1 - 1], imp_len))
    for b, cv, iv in trig_vals:
        corr[b], imp[b] = cv, iv
    return {"corr_ext": corr, "imp_len": imp}


def levels_s6(ctx: Dict, W: int = 24) -> Dict[str, np.ndarray]:
    """S6: экстремум коррекции = минимум lo с максимума окна W по бар t; длина импульса = максимум хода
    close за W баров в последних W барах (та же мера, что в `det_s6`); экстремум бара-сжатия = lo[t−1]."""
    n, hi, lo, cl = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"]
    imp_len = _roll_max(cl - _shift(cl, W), W)
    a = _roll_argmax_abs(hi, W)
    corr = np.full(n, np.nan)
    for t in range(n):
        if np.isfinite(a[t]):
            corr[t] = lo[int(a[t]):t + 1].min()
    return {"corr_ext": corr, "imp_len": imp_len, "bar_ext": _shift(lo, 1)}


def pivot_lows_asof(ctx: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Последний подтверждённый пивот-минимум ZigZag (знаковое пространство), известный на закрытии бара t:
    (цена, бар подтверждения); NaN / −1 до первого пивота. Для выхода «слом следующего встречного пивота»."""
    n, zz = ctx["n"], ctx["zz"]
    pl = zz[zz["kind"] == -1].sort_values("conf_idx")
    conf, price = pl["conf_idx"].to_numpy(int), pl["price"].to_numpy(float)
    p, c = np.full(n, np.nan), np.full(n, -1, dtype=int)
    if len(conf):
        pos = np.searchsorted(conf, np.arange(n), side="right") - 1
        ok = pos >= 0
        p[ok], c[ok] = price[pos[ok]], conf[pos[ok]]
    return p, c


def select_events(trig: np.ndarray, allowed: np.ndarray, gap: int = HOLD_BARS) -> np.ndarray:
    """События: триггер ∧ разрешение (режим, валидность), затем прореживание — не чаще одного на gap баров
    (одна позиция на пару, как на стенде)."""
    cand = np.flatnonzero(trig & allowed)
    keep, last = [], -10 ** 9
    for t in cand:
        if t - last >= gap:
            keep.append(int(t))
            last = t
    return np.asarray(keep, dtype=int)


# ==============================================================================================
# Цикл 2 (бриф `agent/factory/briefs/ICI_v2_2026-10.md`; журнал §1a S15 / S16, §1a.3 S9–S14) — добавлено 20.10
# директором factory-ici2. Детекторы S1–S8 и `all_setups` выше НЕ менялись: набор цикла 2 — отдельная функция
# `all_setups_v2` (регрессия: events.csv / placebo.csv цикла 1 бит-в-бит при `ici_events.py run --set v1`).
# Всё — в знаковом пространстве (лонг-описание: импульс 1 вверх, коррекция вниз, вход вверх); шорт — зеркальные ряды.
# ==============================================================================================
def det_s9(ctx: Dict, n_ch: int = 50, inside_min: int = 3, wait: int = 48) -> Det:
    """S9 «повторный пробой канала»: закрытие выше максимума предыдущих n_ch баров (канал фиксируется на баре пробоя:
    верх U, середина M); коррекция — ≥ inside_min закрытий подряд обратно внутри канала (≤ U) без пересечения середины
    (lo ≥ M); триггер — новое закрытие выше того же U. Структура снимается при lo < M или через wait баров
    (тех. предел, как ожидание S4)."""
    n, hi, lo, cl = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"]
    up = _shift(_roll_max(hi, n_ch), 1)
    dn = _shift(_roll_min(lo, n_ch), 1)
    armed, trig = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    b, U, M, ins = -1, np.nan, np.nan, 0
    for t in range(n):
        if b >= 0:
            if t - b > wait or lo[t] < M:
                b = -1
            elif cl[t] <= U:
                ins += 1
                armed[t] = True
            else:
                if ins >= inside_min:
                    trig[t] = armed[t] = True
                    b = -1
                    continue
                ins = 0                                # закрытие за U раньше inside_min — пробой продолжается
        if b < 0 and np.isfinite(up[t]) and np.isfinite(dn[t]) and cl[t] > up[t]:
            b, U, M, ins = t, up[t], 0.5 * (up[t] + dn[t]), 0
    return {"S9_donch_rebreak": (trig, armed)}


def det_s10(ctx: Dict, rng_k: float = 1.5, close_q: float = 0.2) -> Det:
    """S10 «импульсный бар»: на баре t−1 — окно коррекции «как S6» (`det_s6`: импульс ≥ 6 ATR за 24 бара, 3–24 бара
    с максимума, цена в полосе EMA10–EMA20); на t — бар с размахом ≥ rng_k ATR, закрытием в верхних close_q
    диапазона и выше максимума предыдущего бара."""
    hi, lo, cl, atr = ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr"]
    armed = _shift_bool(det_s6(ctx)["S6_inside_sq"][1], 1)
    rng = hi - lo
    big = _nan_false(rng >= rng_k * atr) & _nan_false(cl >= hi - close_q * rng) & _nan_false(cl > _shift(hi, 1))
    return {"S10_impulse_bar": (armed & big, armed)}


def det_s11(ctx: Dict, hold: int = 3) -> Det:
    """S11 «крест внутри тренда»: EMA5 ниже EMA20 (встречный крест) держится ≥ hold баров; триггер — обратное
    пересечение EMA5 выше EMA20."""
    e5, e20 = ctx["ema5"], ctx["ema20"]
    below = _nan_false(e5 < e20)
    run = _run_len(below).astype(float)
    armed = below & (run >= hold)
    trig = _nan_false(e5 > e20) & _shift_bool(armed, 1)
    return {"S11_recross": (trig, armed)}


def det_s12(ctx: Dict, rank_q: float = 0.2, sq_min: int = 6, W: int = 24, K: float = 6.0, imp_w: int = 48) -> Det:
    """S12 «сжатие Боллинджера по тренду»: ранг ширины ленты 20 / 2σ за 100 дней (`mr_core.RANK_DAYS`, как bbw_rank MR)
    ≤ rank_q не менее sq_min баров подряд, в последних imp_w барах был импульс ≥ K ATR за W баров (мера S2 / S6);
    триггер — первое закрытие выше верхней ленты (знаковое пространство)."""
    cl, atr = ctx["cl"], ctx["atr"]
    _, _, _, bbw = mc.bbands(ctx["df"]["close"], 20, 2.0)
    rank = mc.rolling_rank(bbw, mc.RANK_DAYS * ctx["bpd"]).to_numpy(float)
    run = _run_len(_nan_false(rank <= rank_q)).astype(float)
    _, up, _, _ = mc.bbands(pd.Series(cl), 20, 2.0)     # лента на знаковом close: верх = −низ оригинала
    up = up.to_numpy(float)
    imp_ok = _nan_false(_roll_max(cl - _shift(cl, W), imp_w) >= K * atr)
    armed = (run >= sq_min) & imp_ok
    trig = _shift_bool(armed, 1) & _nan_false(cl > up) & _nan_false(_shift(cl, 1) <= _shift(up, 1))
    return {"S12_bb_squeeze": (trig, armed)}


def det_s13(ctx: Dict, win: int = 6, pad_d: float = 0.5) -> Det:
    """S13 «откат к дневной структуре»: касание (lo ≤ уровень после закрытия выше него) дневной EMA20 или вчерашнего
    экстремума со стороны тренда (знаковое: вчерашний минимум) — по закрытым дням со сдвигом; уровень фиксируется на
    баре касания; триггер — T-BOS 3 с закрытием выше уровня в окне win баров; отмена — закрытие ниже уровня − pad_d ATR_d
    (стоп за уровень). Два уровня считаются отдельно, события — объединение."""
    n, lo, cl, atr_d, sgn = ctx["n"], ctx["lo"], ctx["cl"], ctx["atr_d"], ctx["sgn"]
    df = ctx["df"]
    d = _daily(df)
    e20 = sgn * project_daily(mc.ema(d["close"], 20).shift(1), df.index).to_numpy(float)
    prev_x = (project_daily(d["low"].shift(1), df.index).to_numpy(float) if sgn > 0
              else -project_daily(d["high"].shift(1), df.index).to_numpy(float))
    bos = _bos(ctx, 3)
    trig, armed = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for L in (e20, prev_x):
        touch = _nan_false(lo <= L) & _nan_false(_shift(cl, 1) > _shift(L, 1))
        t0, L0, ad0 = -1, np.nan, np.nan
        for t in range(1, n):
            if t0 < 0 and touch[t]:
                t0, L0, ad0 = t, L[t], atr_d[t]
            if t0 >= 0:
                if t - t0 > win or not (cl[t] >= L0 - pad_d * ad0):
                    t0 = -1
                    continue
                armed[t] = True
                if bos[t] and cl[t] > L0:
                    trig[t] = True
                    t0 = -1
    return {"S13_daily_level": (trig, armed)}


def det_s14(ctx: Dict, adx_min: float = 25.0, rmin: int = 3, rmax: int = 5) -> Det:
    """S14 «три бара против»: дневной ADX14 ≥ adx_min и DI в сторону сделки (закрытые дни, сдвиг на день); на t−1
    закончилась серия rmin…rmax закрытий против подряд (close < close[−1]), в которой цена коснулась EMA20 2h;
    триггер — закрытие выше максимума последнего встречного бара."""
    n, hi, lo, cl, sgn = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["sgn"]
    df = ctx["df"]
    d = _daily(df)
    adx_d, dip, dim = mc.adx(d, 14)
    st = ((adx_d >= adx_min) & ((dip > dim) if sgn > 0 else (dim > dip))).astype(float).where(adx_d.notna())
    adx_ok = project_daily(st.shift(1), df.index).to_numpy(float) == 1.0
    run = _run_len(_nan_false(cl < _shift(cl, 1)))
    last_touch = _last_true_idx(_nan_false(lo <= ctx["ema20"]))
    touched = (run >= 1) & (last_touch > np.arange(n) - run)
    armed = adx_ok & _shift_bool((run >= rmin) & (run <= rmax) & touched, 1)
    return {"S14_three_bars": (armed & _nan_false(cl > _shift(hi, 1)), armed)}


# ---- S15 «MR-сетап как коррекция» (журнал §1a S15; указание пользователя 20.10 п. 1) ---------------------------------
S15_FRAMES: Dict[str, Tuple[str, Dict]] = {          # параметры каркасов — бриф v2 §2 (K2·388 lo 25 / hi 75)
    "K2": ("K2", {"lo": 25.0, "hi": 75.0}), "K1": ("K1", {"k": 2.0}),
    "K3": ("K3", {"dev": 1.5, "candle": "any"}), "K4": ("K4", {"n": 40}),
}
S15_VARIANTS: Dict[str, Dict] = {
    "S15_K2": {"frame": "K2"},
    "S15_K2_o05": {"frame": "K2", "over": 0.5}, "S15_K2_o10": {"frame": "K2", "over": 1.0},
    "S15_K2_recross": {"frame": "K2", "kind": "recross"}, "S15_K2_bos3": {"frame": "K2", "kind": "bos3"},
    "S15_K2_candle": {"frame": "K2", "kind": "candle"},
    "S15_K1": {"frame": "K1"}, "S15_K3": {"frame": "K3"}, "S15_K4": {"frame": "K4"},
}


def mr_corr_signal(ctx: Dict, frame: str) -> Tuple[np.ndarray, np.ndarray]:
    """Сигнал MR «начало коррекции» и средняя каркаса в знаковом пространстве: лонг ICI (аптренд) — шорт-сигнал MR
    (перекупленность), шорт ICI (даунтренд) — лонг-сигнал MR; средняя × sgn. Каркасы — `mr_core.entry_masks` (одна
    точка истины с MR); индикаторы — `mr_core.build_indicators` на исходном df (кэш в ctx)."""
    key = ("mr", frame)
    if key not in ctx:
        df = ctx["df"]
        if "mr_ind" not in ctx:
            ctx["mr_ind"] = mc.build_indicators(df, ctx["tf"])
        fr, p = S15_FRAMES[frame]
        long_m, short_m, mean = mc.entry_masks(df, ctx["mr_ind"], fr, p)
        sig = (short_m if ctx["sgn"] > 0 else long_m).to_numpy(dtype=bool)
        ctx[key] = (sig, ctx["sgn"] * mean.to_numpy(float))
    return ctx[key]


def s15_struct(ctx: Dict, frame: str = "K2", over: float = 0.0, kind: str = "rej", win: int = 6, touch_wait: int = 48,
               ext_back: int = 6, imp_back: int = 48) -> Dict[str, np.ndarray]:
    """S15 (знаковое пространство). t_s — бар сигнала MR «начало коррекции»; E1 = max hi[t_s − ext_back … t_s]
    (экстремум импульса 1, «L» журнала); P1 = min lo за imp_back баров до бара E1 (начало импульса). Коррекция: касание
    средней M (lo ≤ M − over × ATR) в окне ≤ touch_wait баров после t_s; закрытие ниже P1 — отмена. Триггер после
    касания в окне ≤ win баров: rej — закрытие выше максимума предыдущего бара (отказ от средней); recross — закрытие
    выше M после закрытия не выше M; bos3 — T-BOS 3; candle — свеча `candle_any` в окне [касание, касание + 2].
    Новый сигнал MR до касания перезапускает структуру. Уровни на барах окна и триггерах: e1, p1, corr (min lo с t_s по
    бар — экстремум коррекции для стопа), mean."""
    key = ("s15", frame, over, kind, win, touch_wait, ext_back, imp_back)
    if key in ctx:
        return ctx[key]
    n, hi, lo, cl, atr, cnd = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr"], ctx["candle"]
    sig, M = mr_corr_signal(ctx, frame)
    bos = _bos(ctx, 3)
    kwin = 2 if kind == "candle" else win
    trig, armed = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    e1v, p1v, cv, mv = (np.full(n, np.nan) for _ in range(4))
    ts, touched = -1, -1
    E1 = P1 = corr = np.nan
    for t in range(n):
        if ts >= 0:
            if lo[t] < corr:
                corr = lo[t]
            if not (cl[t] >= P1):
                ts = -1
            elif touched < 0:
                if t - ts > touch_wait:
                    ts = -1
                elif lo[t] <= M[t] - over * atr[t]:
                    touched = t
            if ts >= 0 and touched >= 0:
                k = t - touched
                if k > kwin:
                    ts = -1
                else:
                    if kind == "rej":
                        hit = k >= 1 and cl[t] > hi[t - 1]
                    elif kind == "recross":
                        hit = k >= 1 and cl[t] > M[t] and cl[t - 1] <= M[t - 1]
                    elif kind == "bos3":
                        hit = k >= 1 and bool(bos[t])
                    else:
                        hit = bool(cnd[t])
                    if hit:
                        trig[t] = armed[t] = True
                        e1v[t], p1v[t], cv[t], mv[t] = E1, P1, corr, M[t]
                        ts = -1
            if ts >= 0:
                armed[t] = True
                e1v[t], p1v[t], cv[t], mv[t] = E1, P1, corr, M[t]      # уровни окна — для плацебо триггера (ступень 2)
        if sig[t] and (ts < 0 or touched < 0):
            j0 = max(0, t - ext_back)
            ie = j0 + int(np.argmax(hi[j0:t + 1]))
            if ie - imp_back >= 0:
                ts, touched = t, -1
                E1, P1, corr = hi[ie], float(np.min(lo[ie - imp_back:ie])), lo[t]
    res = {"trig": trig, "armed": armed, "e1": e1v, "p1": p1v, "corr": cv, "mean": mv}
    ctx[key] = res
    return res


def det_s15(ctx: Dict) -> Det:
    """S15 — опорный узел K2 (отказ от средней, перелёт 0) и оси §2 брифа v2 (перелёт, триггер, каркас)."""
    out: Det = {}
    for name, kw in S15_VARIANTS.items():
        r = s15_struct(ctx, **kw)
        out[name] = (r["trig"], r["armed"])
    return out


# ---- S16 «Два подтверждённых экстремума» (журнал §1a S16; указание пользователя 20.10 п. 2) -------------------------
S16_VARIANTS: Dict[str, Dict] = {
    "S16_ext2": {}, "S16_o12": {"O": 12}, "S16_k2": {"K": 2.0}, "S16_k6": {"K": 6.0}, "S16_k0": {"K": 0.0},
    "S16_nodepth": {"depth_on": False},
}


def ext_confirmed(x: np.ndarray, O: int, is_max: bool) -> np.ndarray:
    """Причинное подтверждение экстремума метки `ext_O` (argrelextrema greater_equal / less_equal, порядок O): флаг на
    баре t = i + O, если x[i] — максимум (минимум) окна [i − O, i + O]; раньше бара i + O экстремум неизвестен."""
    w = 2 * O + 1
    ref = _roll_max(x, w) if is_max else _roll_min(x, w)
    c = _shift(x, O)
    return _nan_false(c >= ref) if is_max else _nan_false(c <= ref)


def s16_struct(ctx: Dict, O: int = 6, K: float = 4.0, d_lo: float = 0.3, d_hi: float = 0.8, depth_on: bool = True,
               far: int = 48) -> Dict[str, np.ndarray]:
    """S16 (знаковое пространство). E1 — последний подтверждённый локальный максимум порядка O (бар i1, подтверждение
    i1 + O); P1 = min lo на барах [i1 − far, i1 − 2O] («2O…48 баров до E1», дословно журнала); сила E1 − P1 ≥ K × ATR[i1].
    Структура жива, пока hi ≤ E1 и close ≥ P1; новый подтверждённый максимум её заменяет. E2 — подтверждённый
    локальный минимум того же порядка после E1, являющийся минимумом lo с E1 (экстремум коррекции); P1 < E2 < E1,
    глубина (E1 − E2) / (E1 − P1) ∈ [d_lo, d_hi] (depth_on). Триггер — бар подтверждения E2 (i2 + O), один на E1.
    Уровни на барах окна и триггерах: e1, p1, e2 (на триггере — E2, в окне — текущий min lo с E1)."""
    key = ("s16", O, K, d_lo, d_hi, depth_on, far)
    if key in ctx:
        return ctx[key]
    n, hi, lo, cl, atr = ctx["n"], ctx["hi"], ctx["lo"], ctx["cl"], ctx["atr"]
    cmax, cmin = ext_confirmed(hi, O, True), ext_confirmed(lo, O, False)
    trig, armed = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    e1v, e2v, p1v = (np.full(n, np.nan) for _ in range(3))
    live, i1 = False, -1
    E1 = P1 = np.nan
    low_since = np.inf
    for t in range(n):
        if live:
            if lo[t] < low_since:
                low_since = lo[t]
            if hi[t] > E1 or cl[t] < P1:
                live = False
        if live and cmin[t]:
            i2 = t - O
            if i2 > i1 and lo[i2] <= low_since:
                E2 = lo[i2]
                if P1 < E2 < E1 and ((not depth_on) or (d_lo <= (E1 - E2) / (E1 - P1) <= d_hi)):
                    trig[t] = armed[t] = True
                    e1v[t], e2v[t], p1v[t] = E1, E2, P1
                    live = False
        if cmax[t]:
            i = t - O
            live = False
            if i - far >= 0 and np.isfinite(atr[i]):
                E1n, P1n = hi[i], float(np.min(lo[i - far:i - 2 * O + 1]))
                if E1n - P1n >= K * atr[i] and np.min(cl[i + 1:t + 1]) >= P1n:
                    live, i1, E1, P1 = True, i, E1n, P1n
                    low_since = float(np.min(lo[i + 1:t + 1]))
        if live:
            armed[t] = True
            e1v[t], e2v[t], p1v[t] = E1, low_since, P1          # окно: e2 = текущий экстремум коррекции (для плацебо триггера)
    res = {"trig": trig, "armed": armed, "e1": e1v, "e2": e2v, "p1": p1v}
    ctx[key] = res
    return res


def det_s16(ctx: Dict) -> Det:
    """S16 — опорный узел (O 6, сила ≥ 4 ATR, глубина 0.3–0.8) и оси; S16_bos — опорный + T-BOS 3 на баре подтверждения
    E2 (квалификатор); S16_k0 — без условия силы E1 (контроль брифа v2 ступени 2)."""
    out: Det = {}
    for name, kw in S16_VARIANTS.items():
        r = s16_struct(ctx, **kw)
        out[name] = (r["trig"], r["armed"])
    t0, a0 = out["S16_ext2"]
    out["S16_bos"] = (t0 & _bos(ctx, 3), a0)
    return out


def s16_kw(variant: str) -> Dict:
    """Параметры структуры S16 по имени варианта; суффикс «_bos» — та же структура + квалификатор T-BOS 3 на баре
    подтверждения E2 (S16_bos — опорная структура; S16_k2_bos — сочетание осей стенда, итерация 2 цикла 2)."""
    base = variant[:-4] if variant.endswith("_bos") else variant
    return dict(S16_VARIANTS.get(base, {}))


def ext_lower_low_conf(ctx: Dict, O: int = 6) -> np.ndarray:
    """Выход T_struct S16 (знаковое пространство): на баре t подтверждён локальный минимум порядка O (тот же детектор
    `ext_confirmed`), и он ниже предыдущего подтверждённого минимума — структура «повышающихся минимумов» сломана."""
    lo = ctx["lo"]
    out = np.zeros(ctx["n"], dtype=bool)
    prev = np.nan
    for t in np.flatnonzero(ext_confirmed(lo, O, False)):
        p = lo[t - O]
        if np.isfinite(prev) and p < prev:
            out[t] = True
        prev = p
    return out


DETECTORS_V2: Dict[str, Callable[[Dict], Det]] = {
    "S9": det_s9, "S10": det_s10, "S11": det_s11, "S12": det_s12, "S13": det_s13, "S14": det_s14,
    "S15": det_s15, "S16": det_s16,
}


def all_setups_v2(ctx: Dict) -> Det:
    """Сетапы цикла 2 (S9–S16) и варианты S15 / S16 для одной стороны."""
    out: Det = {}
    for f in DETECTORS_V2.values():
        out.update(f(ctx))
    return out
